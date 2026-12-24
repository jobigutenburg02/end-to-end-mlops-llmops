"""
Start over with a clean slate (deletes your local MLflow data and prediction logs).
Stop the MLflow and API windows first.

    python reset.py
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).parent
targets = [ROOT / "mlflow.db", ROOT / "mlartifacts", ROOT / "predictions.db", ROOT / "monitoring_report.html"]

answer = input("This deletes your local runs, models and prediction logs. Type 'haan' (yes) to continue: ")
if answer.strip().lower() in {"haan", "han", "yes", "y"}:
    for t in targets:
        if t.is_dir():
            shutil.rmtree(t)
        elif t.exists():
            t.unlink()
    print("Done. Fresh start, like Monday morning. Restart start_mlflow.py and begin at Lab 1.")
else:
    print("Nothing deleted.")
