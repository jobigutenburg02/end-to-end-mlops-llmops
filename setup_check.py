"""LAB 0: check your laptop is ready.     python setup_check.py"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
ok = True


def check(label, cond, fix=""):
    global ok
    print(f"  [{'OK ' if cond else 'FIX'}] {label}" + ("" if cond else f"   ->  {fix}"))
    ok &= bool(cond)


print("SutlejPay workshop: environment check\n")
check(f"Python {sys.version.split()[0]} (3.10 to 3.13)", (3, 10) <= sys.version_info[:2] <= (3, 13),
      "install Python 3.10 to 3.13")
for pkg in ["mlflow", "sklearn", "pandas", "matplotlib", "fastapi", "uvicorn", "requests"]:
    try:
        m = importlib.import_module(pkg)
        check(f"{pkg} {getattr(m, '__version__', '')}", True)
    except ImportError:
        check(pkg, False, "pip install -r requirements.txt")

check("data files", (Path(__file__).parent / "data" / "loans_train.csv").exists(), "python data/generate_data.py")

from common import TEAM, TRACKING_URI  # noqa: E402

try:
    import requests
    up = requests.get(f"{TRACKING_URI}/health", timeout=3).ok
except Exception:
    up = False
check(f"MLflow server at {TRACKING_URI}", up, "run  python start_mlflow.py  in another window")

print(f"\n  Your team: {TEAM}   (change it in workshop_config.txt)")
print("\nREADY! Sab set hai (all set). Go to Lab 1." if ok else "\nFix the lines marked FIX, then run this again.")
