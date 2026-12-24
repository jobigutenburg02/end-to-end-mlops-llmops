"""Shared settings and helpers for every lab. You do not need to edit this file."""
import logging
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("mlflow.pyfunc", "mlflow.tracking._model_registry", "mlflow.models", "mlflow.store",
              "mlflow.tracking.fluent", "mlflow.agent", "mlflow.tracing"):
    logging.getLogger(_name).setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def _read_config():
    cfg = {"team": "team-chai", "mlflow_server": "http://127.0.0.1:5000"}
    path = ROOT / "workshop_config.txt"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip()
    cfg["team"] = re.sub(r"[^a-z0-9-]+", "-", cfg["team"].lower()).strip("-") or "team-chai"
    return cfg


CONFIG = _read_config()
TEAM = CONFIG["team"]
TRACKING_URI = CONFIG["mlflow_server"]
SERVICE_URL = "http://127.0.0.1:8000"

EXPERIMENT = f"sutlejpay-credit-risk/{TEAM}"
MODEL_NAME = f"sutlejpay-credit-risk-{TEAM}"
MONITOR_EXPERIMENT = f"sutlejpay-monitoring/{TEAM}"
LLM_EXPERIMENT = f"sutlejpay-sahayak/{TEAM}"
PROMPT_NAME = f"sahayak-message-{TEAM}"

NUMERIC = ["age", "monthly_income", "loan_amount", "tenure_months", "cibil_score", "existing_emi", "missed_emis_2y"]
CATEGORICAL = ["occupation", "city", "loan_purpose"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "defaulted"

# ---- The business lens -------------------------------------------------------
# Approve someone who stops paying  -> SutlejPay loses about half the loan.
# Reject someone who would have paid -> SutlejPay loses the interest it would have earned.
LOSS_IF_DEFAULT = 0.50
MARGIN_IF_GOOD = 0.08


def load(name):
    return pd.read_csv(DATA / f"loans_{name}.csv")


def business_cost(y_true, p_default, threshold, loan_amount):
    """Rupees lost through wrong decisions. We reject when p_default >= threshold."""
    y = np.asarray(y_true)
    reject = np.asarray(p_default) >= threshold
    amt = np.asarray(loan_amount, dtype=float)
    approved_defaulter = (~reject) & (y == 1)
    rejected_good_payer = reject & (y == 0)
    return float((approved_defaulter * amt * LOSS_IF_DEFAULT).sum() + (rejected_good_payer * amt * MARGIN_IF_GOOD).sum())


def best_threshold(y_true, p_default, loan_amount):
    grid = np.round(np.arange(0.05, 0.91, 0.01), 2)
    costs = [business_cost(y_true, p_default, t, loan_amount) for t in grid]
    i = int(np.argmin(costs))
    return float(grid[i]), float(costs[i])


def lakh(rupees):
    return round(rupees / 1e5, 2)


def banner(text):
    print("\n" + "=" * 72 + f"\n  {text}\n" + "=" * 72)
