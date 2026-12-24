"""
LAB 4a: Health check for the live model                       (part of Lab 4)
====================================================================================
A model without monitoring is like riding a bike without a helmet: fine, until it isn't.

This reads every decision the API logged and checks four things:
  1. System    : is it fast?                    (latency)
  2. Data      : do today's applicants look like the training data?   (PSI per feature)
                 PSI below 0.10 = stable | 0.10 to 0.25 = watch | above 0.25 = drifted
  3. Model     : how many does it approve?
  4. Business  : how much money do its mistakes cost?
                 In real life you learn this months later, when EMIs are missed.
                 Here we cheat with a time machine: the true outcomes are in data/.

Run:   python lab4_monitor.py            # everything so far
       python lab4_monitor.py --last 400  # only the latest 400 requests
Opens: monitoring_report.html (double-click it), and logs a health-check run to MLflow.
"""
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import mlflow
import numpy as np
import pandas as pd

from common import CATEGORICAL, MODEL_NAME, MONITOR_EXPERIMENT, NUMERIC, ROOT, TEAM, TRACKING_URI, banner, \
    business_cost, lakh, load

DB = ROOT / "predictions.db"
WATCH, ALERT = 0.10, 0.25   # EXERCISE 5 (optional): what happens if ALERT is 0.10?


def psi(reference, current, categorical=False):
    if categorical:
        cats = sorted(set(reference) | set(current))
        r = reference.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
        c = current.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    else:
        edges = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(reference, edges)[0] / len(reference)
        c = np.histogram(current, edges)[0] / len(current)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def label(v):
    return "DRIFTED" if v > ALERT else "WATCH" if v > WATCH else "STABLE"


def main():
    last = int(sys.argv[sys.argv.index("--last") + 1]) if "--last" in sys.argv else 0
    if not DB.exists():
        sys.exit("No predictions yet. Start lab3_serve.py and run lab3_traffic.py first.")
    with closing(sqlite3.connect(DB)) as con:
        logs = pd.read_sql("SELECT * FROM predictions ORDER BY ts", con)
    logs = logs.tail(last) if last else logs
    live = pd.DataFrame([json.loads(x) for x in logs["features"]])
    train = load("train")

    lat = logs["latency_ms"]
    drift = {c: psi(train[c], live[c]) for c in NUMERIC}
    drift.update({c: psi(train[c], live[c], categorical=True) for c in CATEGORICAL})
    drift = dict(sorted(drift.items(), key=lambda kv: -kv[1]))
    approval = float((logs["decision"] == "APPROVE").mean())

    truth = pd.concat([load("live_normal"), load("live_diwali")])[["application_id", "defaulted", "loan_amount"]]
    j = logs.merge(truth, on="application_id")
    default_rate = float(j["defaulted"].mean()) if len(j) else float("nan")
    cost_per_1000 = lakh(business_cost(j["defaulted"], (j["decision"] == "REJECT").astype(float), 0.5,
                                       j["loan_amount"]) / max(len(j), 1) * 1000)
    alerts = [f"{f} has drifted (PSI {v:.2f})" for f, v in drift.items() if v > ALERT]

    banner(f"Lab 4 | {TEAM} | health check on {len(logs)} decisions")
    print(f"  1. System    typical {lat.median():.0f} ms, slowest 5% above {lat.quantile(.95):.0f} ms")
    print(f"  2. Data      " + ", ".join(f"{f} {v:.2f} {label(v)}" for f, v in list(drift.items())[:4]) + ", ...")
    print(f"  3. Model     approves {approval:.0%} of applicants")
    print(f"  4. Business  {default_rate:.1%} stopped paying; mistakes cost Rs {cost_per_1000} lakh per 1,000 applications")
    print("\n  ALERTS: " + ("; ".join(alerts) + "\n  Arre baap re! Time to act. Next: python lab4_respond.py retrain"
                            if alerts else "none. Sab changa si! (All is well!)"))

    rows = "".join(
        f"<tr><td>{f}</td><td>{v:.3f}</td><td><div class='bar' style='width:{min(v / 0.6, 1) * 220:.0f}px;"
        f"background:{'#c0392b' if v > ALERT else '#e8a33d' if v > WATCH else '#2e9e6b'}'></div></td>"
        f"<td class='{label(v)}'>{label(v)}</td></tr>" for f, v in drift.items())
    tiles = [("Decisions", len(logs)), ("Typical latency", f"{lat.median():.0f} ms"), ("Approval rate", f"{approval:.0%}"),
             ("Stopped paying", f"{default_rate:.1%}"), ("Cost per 1,000 apps", f"Rs {cost_per_1000} L"),
             ("Model versions", ", ".join(f"v{v}" for v in logs["model_version"].unique()))]
    html = ("<!doctype html><meta charset='utf-8'><title>SutlejPay model health</title><style>"
            "body{font-family:system-ui,sans-serif;margin:32px;color:#1d2433;max-width:900px}"
            ".t{display:inline-block;border:1px solid #dde3ec;border-radius:10px;padding:10px 16px;margin:0 10px 10px 0}"
            ".k{font-size:12px;color:#5b6475}.v{font-size:22px;font-weight:600}table{border-collapse:collapse;width:100%}"
            "td,th{padding:6px 8px;border-bottom:1px solid #eef1f5;text-align:left}.bar{height:12px;border-radius:6px}"
            ".DRIFTED{color:#c0392b;font-weight:600}.WATCH{color:#b7791f}.STABLE{color:#2e9e6b}"
            "ul{background:#fff5f5;border-radius:8px;padding:12px 28px}</style>"
            f"<h1>SutlejPay loan model: health report</h1><p>{MODEL_NAME} | {len(logs)} decisions</p>"
            + "".join(f"<div class='t'><div class='k'>{k}</div><div class='v'>{v}</div></div>" for k, v in tiles)
            + "<h2>Alerts</h2><ul>" + ("".join(f"<li>{a}</li>" for a in alerts) or "<li>All green</li>") + "</ul>"
            + "<h2>Do today's applicants look like the training data?</h2><table><tr><th>Feature</th><th>PSI</th>"
            + f"<th></th><th>Status</th></tr>{rows}</table>")
    (ROOT / "monitoring_report.html").write_text(html, encoding="utf-8")

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(MONITOR_EXPERIMENT)
    with mlflow.start_run(run_name=f"health-check-{len(logs)}"):
        mlflow.set_tags({"event": "health_check", "team": TEAM})
        mlflow.log_metrics({"decisions": len(logs), "latency_p50_ms": lat.median(), "approval_rate": approval, "default_rate": default_rate,
                            "cost_per_1000_lakh": cost_per_1000, "alerts": len(alerts),
                            **{f"psi_{k}": v for k, v in drift.items()}})
        mlflow.log_artifact(str(ROOT / "monitoring_report.html"))
    print("\n  Report saved: monitoring_report.html (also logged to MLflow)")


if __name__ == "__main__":
    main()
