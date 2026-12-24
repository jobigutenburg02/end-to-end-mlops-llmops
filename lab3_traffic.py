"""
Send a batch of real-looking loan applications to the API.

    python lab3_traffic.py normal      # a normal September (300 applications)
    python lab3_traffic.py diwali      # the Diwali rush (400 applications) -> Lab 4
"""
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import requests

from common import FEATURES, MONITOR_EXPERIMENT, SERVICE_URL, TEAM, TRACKING_URI, load

scenario = sys.argv[1] if len(sys.argv) > 1 else "normal"
if scenario not in ("normal", "diwali"):
    sys.exit("Use:  python lab3_traffic.py normal   or   python lab3_traffic.py diwali")
n = 300 if scenario == "normal" else 400

df = load(f"live_{scenario}").head(n)
decisions, versions, latency = Counter(), Counter(), []
NAMES = ["Gurpreet", "Ananya", "Rahul", "Simran", "Arjun", "Meera", "Harpreet", "Karthik", "Priya", "Vikram",
         "Fatima", "Joseph", "Navjot", "Ishita", "Aman", "Kavya"]
PURPOSE = {"smartphone": "a phone", "two_wheeler": "a bike", "home_appliance": "an appliance", "wedding": "a wedding",
           "education": "education", "agri_equipment": "a tractor", "business": "the business"}
print(f"Sending {n} {scenario} applications" + (" ... Diwali sale shuru! (The sale has begun!)" if scenario == "diwali" else " ..."))
t0 = time.time()
for _, r in df.iterrows():
    body = {"application_id": r["application_id"], **{k: (r[k].item() if hasattr(r[k], "item") else r[k])
                                                        for k in FEATURES}}
    try:
        res = requests.post(f"{SERVICE_URL}/predict", json=body, timeout=10).json()
    except requests.RequestException:
        sys.exit("Cannot reach the API. Is  python lab3_serve.py  running in its own window?")
    decisions[res["decision"]] += 1
    versions[res["model_version"]] += 1
    latency.append(res["latency_ms"])
    i = sum(decisions.values())
    # live ticker: one line that keeps updating, so you can watch the shop at work
    line = (f"  {i:3d}/{n}  APPROVE {decisions['APPROVE']:3d}  REJECT {decisions['REJECT']:3d}  |  "
            f"{NAMES[i % len(NAMES)]}, {r['city']}, Rs {r['loan_amount']:,.0f} for {PURPOSE[r['loan_purpose']]}"
            f" -> {res['decision']} (v{res['model_version']}, {res['latency_ms']:.0f} ms)")
    print("\r" + line.ljust(118)[:118], end="", flush=True)
print()

latency.sort()
print(f"Done in {time.time() - t0:.1f} s")
print(f"  Approved {decisions['APPROVE']}, rejected {decisions['REJECT']}  (approval rate {decisions['APPROVE'] / n:.0%})")
print(f"  Answered by model version(s): {dict(versions)}")
print(f"  Speed: typical {latency[n // 2]:.0f} ms, slowest 5% above {latency[int(n * 0.95)]:.0f} ms")

# Tell MLflow (and the room's Mission Control screen) what just happened. Never blocks the lab.
try:
    import mlflow
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(MONITOR_EXPERIMENT)
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()), mlflow.start_run(run_name=f"traffic-{scenario}"):
        mlflow.set_tags({"event": "traffic", "scenario": scenario, "team": TEAM})
        mlflow.log_metrics({"decisions": n, "approved": decisions["APPROVE"], "rejected": decisions["REJECT"],
                            "latency_p50_ms": latency[n // 2]})
except Exception:
    pass
