"""
TraceLens ML backend (Phase 2 of the roadmap).

Same pipeline as the browser prototype, but with real ML libraries:
  parse -> template mining (masking) -> TF-IDF + DBSCAN (cosine) clustering
  -> IsolationForest anomaly detection on per-minute features
  -> priority scoring -> knowledge-base suggestions

Usage:
  pip install -r requirements.txt
  python tracelens_ml.py ../samples/ecommerce_incident.log      # CLI report
  uvicorn tracelens_ml:app --reload                              # REST API on :8000
      POST /analyze  (multipart file upload)  -> JSON report
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer

# ---------------------------------------------------------------- parsing
RE_TS = re.compile(r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?)")
RE_LEVEL = re.compile(r"\b(FATAL|CRITICAL|ERROR|ERR|WARNING|WARN|INFO|DEBUG|TRACE)\b", re.I)
RE_SVC = re.compile(r"\[([a-zA-Z][\w.-]{1,40})\]")
RE_LAT = re.compile(r"\b(?:latency|duration|took|elapsed)[=:\s]+(\d+(?:\.\d+)?)\s*ms", re.I)
RE_STATUS = re.compile(r"\bstatus(?:_code)?[=:\s]+(\d{3})\b", re.I)
RE_CONT = re.compile(r"^(\s+at\s|Caused by:|\s{2,}\S|Traceback|\s+File \")")
LEVEL_MAP = {"CRITICAL": "FATAL", "ERR": "ERROR", "WARNING": "WARN", "TRACE": "DEBUG"}


def parse(text: str) -> pd.DataFrame:
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        if rows and RE_CONT.match(line) and not RE_TS.search(line):
            rows[-1]["stack"] += line + "\n"
            continue
        if line.lstrip().startswith("{"):
            try:
                o = json.loads(line)
                lvl = str(o.get("level", "INFO")).upper()
                rows.append(dict(ts=o.get("timestamp") or o.get("time"), level=LEVEL_MAP.get(lvl, lvl),
                                 service=o.get("service", "unknown"), message=str(o.get("msg") or o.get("message", "")),
                                 latency=o.get("latency_ms"), status=o.get("status_code"), stack="", raw=line))
                continue
            except json.JSONDecodeError:
                pass
        ts, lv, sv = RE_TS.search(line), RE_LEVEL.search(line), RE_SVC.search(line)
        lat, st = RE_LAT.search(line), RE_STATUS.search(line)
        msg = line
        for m in (ts, lv, sv):
            if m:
                msg = msg.replace(m.group(0), "", 1)
        lvl = lv.group(1).upper() if lv else "INFO"
        rows.append(dict(ts=ts.group(1) if ts else None, level=LEVEL_MAP.get(lvl, lvl),
                         service=sv.group(1) if sv else "unknown", message=msg.strip(" -:|"),
                         latency=float(lat.group(1)) if lat else None,
                         status=int(st.group(1)) if st else None, stack="", raw=line))
    df = pd.DataFrame(rows)
    df["t"] = pd.to_datetime(df["ts"], errors="coerce", utc=True).ffill()
    df.loc[(df["status"].fillna(0) >= 500) & (df["level"] == "INFO"), "level"] = "ERROR"
    return df


# ---------------------------------------------------------------- template mining
MASKS = [
    (r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", "<UUID>"),
    (r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b", "<IP>"),
    (r"https?://\S+", "<URL>"),
    (r"\b[0-9a-f]{12,}\b", "<HASH>"),
    (r"\b(req_id|trace_id|user_id|order_id|session|txn|id)[=:]\s*[\w-]+", r"\1=<ID>"),
    (r"\"[^\"]{0,120}\"", "<STR>"),
    (r"/\d+(?=/|\b)", "/<NUM>"),
    (r"(?<=[a-z_])\d+\b", "<NUM>"),
    (r"\b\d+(?:\.\d+)?\b", "<NUM>"),
]


def to_template(msg: str) -> str:
    s = msg.split("\n")[0]
    for pat, rep in MASKS:
        s = re.sub(pat, rep, s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip()[:220]


# ---------------------------------------------------------------- knowledge base
KB = [
    ("DB connection pool exhausted", r"pool|too many connections|hikari", "Fix connection leaks, tune pool size, add circuit breaker."),
    ("Out of memory", r"out ?of ?memory|heap space|oomkilled", "Profile heap, stream large payloads, bound caches."),
    ("Upstream timeout", r"timed? ?out|timeout|deadline exceeded", "Find the slow dependency, add timeouts + backoff + circuit breaker."),
    ("Upstream 5xx errors", r"\b50[234]\b|bad gateway|service unavailable", "Correlate with downstream errors; fallback responses."),
    ("Null / undefined access", r"nullpointer|cannot read propert|undefined|nonetype", "Guard the failing line; validate upstream data."),
    ("Slow database query", r"slow query|full table scan", "EXPLAIN the query, add indexes, paginate."),
    ("Auth failures", r"unauthori[sz]ed|\b401\b|token expired|jwt", "Check token refresh flow and clock skew."),
    ("Service unreachable", r"econnrefused|enotfound|connection refused", "Check target health, DNS, service discovery."),
    ("Disk space", r"no space left|enospc|disk usage", "Free space, enable log rotation, alert at 80%."),
    ("Rate limited", r"rate limit|\b429\b", "Client throttling + exponential backoff."),
    ("Payload parsing error", r"json|unexpected token|parse error", "Validate content-type and schema before parsing."),
    ("Message queue backlog", r"kafka|consumer lag|rabbit", "Scale consumers, dead-letter poison messages."),
    ("Payment failures", r"card declined|payment", "Separate user declines from provider errors; idempotency keys."),
]


def suggest(text: str):
    for title, pat, fix in KB:
        if re.search(pat, text, re.I):
            return title, fix
    return "Unclassified error", "Reproduce with a request ID; check recent deploys."


# ---------------------------------------------------------------- pipeline
def analyze(text: str, eps: float = 0.35, slow_ms: float | None = None) -> dict:
    df = parse(text)
    med_lat = df["latency"].dropna().median() if df["latency"].notna().any() else 0
    slow_ms = slow_ms or max(1000, 6 * (med_lat or 0))
    is_err = df["level"].isin(["ERROR", "FATAL"])
    is_warn = df["level"] == "WARN"
    is_slow = df["latency"].fillna(0) >= slow_ms
    ev = df[is_err | is_warn | is_slow].copy()
    ev["category"] = np.where(ev["level"].isin(["ERROR", "FATAL"]), "error", np.where(ev["level"] == "WARN", "warn", "perf"))
    ev["template"] = ev["message"].map(to_template)

    # --- clustering unique templates with TF-IDF + DBSCAN (cosine distance)
    uniq = ev.groupby(["category", "service", "template"]).size().reset_index(name="n")
    docs = (uniq["service"] + " " + uniq["template"]).tolist()
    X = TfidfVectorizer(token_pattern=r"[A-Za-z<>_]{2,}").fit_transform(docs)
    labels = np.full(len(uniq), -1)
    offset = 0
    for cat in uniq["category"].unique():  # never merge an error with a warning
        idx = np.where(uniq["category"] == cat)[0]
        sub = DBSCAN(eps=eps, min_samples=1, metric="cosine").fit_predict(X[idx])
        labels[idx] = sub + offset
        offset += sub.max() + 1
    uniq["cluster"] = labels
    ev = ev.merge(uniq[["category", "service", "template", "cluster"]], on=["category", "service", "template"])

    # --- anomaly detection: IsolationForest over per-minute features
    m = df.set_index("t").resample("1min")
    feats = pd.DataFrame({
        "total": m.size(),
        "errors": df[is_err].set_index("t").resample("1min").size(),
        "p95": df.set_index("t")["latency"].resample("1min").quantile(0.95),
    }).fillna(0)
    feats["err_rate"] = feats["errors"] / feats["total"].replace(0, 1)
    iso = IsolationForest(contamination=0.08, random_state=0).fit(feats)
    feats["anomaly"] = iso.predict(feats) == -1
    # keep only anomalies that are clearly above baseline (avoid flagging quiet minutes)
    base_err, base_p95 = feats["errors"].median(), feats["p95"].median()
    feats["anomaly"] &= (feats["errors"] > 2 * base_err + 3) | (feats["p95"] > 2.5 * base_p95 + 300)
    anomalous_minutes = set(feats.index[feats["anomaly"]])

    # --- issues + priority
    t0, t1 = df["t"].min(), df["t"].max()
    span = max((t1 - t0).total_seconds(), 1)
    max_n = ev.groupby("cluster").size().max()
    issues = []
    for cid, g in ev.groupby("cluster"):
        top_tpl = g["template"].value_counts().index[0]
        if g["category"].iloc[0] == "perf":
            title, fix = "High latency", "Trace the slow span; check saturation; cache repeated reads."
        else:
            title, fix = suggest(top_tpl + " " + " ".join(g["message"].head(3)))
        n = len(g)
        sev = 1.0 if (g["level"] == "FATAL").any() else {"error": .75, "perf": .55, "warn": .35}[g["category"].iloc[0]]
        freq = math.log10(n + 1) / math.log10(max_n + 1)
        in_burst = g["t"].dt.floor("1min").isin(anomalous_minutes).mean()
        impact = min(1, (g["status"].fillna(0) >= 500).mean() * .5 + (.35 if title in {"DB connection pool exhausted", "Out of memory", "Upstream timeout", "Upstream 5xx errors", "Disk space"} else 0))
        recency = 1 if (g["t"].max() - t0).total_seconds() / span > .9 else 0
        novelty = 1 if (g["t"].min() - t0).total_seconds() / span > .6 else 0
        score = round(32 * sev + 22 * freq + 16 * in_burst + 14 * impact + 9 * recency + 7 * novelty)
        prio = "P1" if score >= 58 else "P2" if score >= 48 else "P3" if score >= 34 else "P4"
        issues.append(dict(priority=prio, score=score, title=title, count=n, services=sorted(g["service"].unique()),
                           template=top_tpl, first_seen=str(g["t"].min()), last_seen=str(g["t"].max()), suggestion=fix))
    issues.sort(key=lambda x: -x["score"])
    return dict(total_lines=len(df), events=len(ev), issue_groups=len(issues),
                anomalous_minutes=[str(x) for x in sorted(anomalous_minutes)], issues=issues)


# ---------------------------------------------------------------- REST API (optional)
try:
    from fastapi import FastAPI, UploadFile

    app = FastAPI(title="TraceLens API")

    @app.post("/analyze")
    async def analyze_endpoint(file: UploadFile):
        return analyze((await file.read()).decode("utf-8", errors="replace"))
except (ImportError, RuntimeError):  # FastAPI is optional for CLI use
    app = None


if __name__ == "__main__":
    report = analyze(open(sys.argv[1], encoding="utf-8").read())
    print(f"{report['total_lines']} lines -> {report['events']} error/warn/slow events -> {report['issue_groups']} issue groups")
    print(f"Anomalous minutes: {len(report['anomalous_minutes'])}  {report['anomalous_minutes'][:3]}...")
    for i in report["issues"]:
        print(f"[{i['priority']}] {i['score']:>3}  {i['title']:<32} x{i['count']:<4} {','.join(i['services'])}")

#---------------------------------------------------------------WORK IS PENDING .....
