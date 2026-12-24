"""
WINDOW 1: start the MLflow server and leave this window alone.

    python start_mlflow.py            # your own laptop (default)
    python start_mlflow.py --shared   # facilitator: one server for the whole room

Then open http://127.0.0.1:5000 in your browser.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
host = "0.0.0.0" if "--shared" in sys.argv else "127.0.0.1"

print("Starting MLflow at http://127.0.0.1:5000  (press Ctrl+C to stop)")
print("Leave this window open, like the chai on the stove. Work in another window.\n")
try:
    subprocess.run([sys.executable, "-m", "mlflow", "server",
                    "--backend-store-uri", "sqlite:///mlflow.db",
                    "--artifacts-destination", "./mlartifacts",
                    "--host", host, "--port", "5000"], cwd=ROOT, check=False)
except KeyboardInterrupt:
    print("\nMLflow stopped. Phir milenge! (See you again!)")
