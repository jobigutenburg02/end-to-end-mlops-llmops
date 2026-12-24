"""
LAB 3 (WINDOW 2): the SutlejPay loan-decision API. Start it and leave this window alone.
====================================================================================
    python lab3_serve.py

What it does:
  * loads models:/<your model>@champion from the registry
  * POST /predict  -> APPROVE or REJECT, the probability, and WHICH model version decided
  * logs every request to predictions.db (Lab 4 watches this log)
  * GET /metrics   -> request count, average latency, approval rate
  * POST /reload   -> picks up a new @champion in seconds, no restart needed

Interactive page to try it by hand: http://127.0.0.1:8000/docs
"""
import json
import sqlite3
import sys
import threading
import time
from contextlib import asynccontextmanager, closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import mlflow
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from mlflow import MlflowClient
from pydantic import BaseModel, Field

from common import FEATURES, MODEL_NAME, ROOT, TRACKING_URI

DB = ROOT / "predictions.db"
state = {"model": None, "version": None}
lock = threading.Lock()
counters = {"requests": 0, "approved": 0, "latency_ms": 0.0}


class Application(BaseModel):
    application_id: str = "walk-in"
    age: int = Field(ge=18, le=75)
    monthly_income: float = Field(gt=0, description="Rupees per month")
    loan_amount: float = Field(gt=0, description="Rupees")
    tenure_months: int = Field(ge=3, le=84)
    cibil_score: float = Field(ge=300, le=900)
    existing_emi: float = Field(ge=0, description="Rupees per month already going to other EMIs")
    missed_emis_2y: int = Field(ge=0, le=24)
    occupation: str = Field(description="salaried, small_business, gig_worker or farmer")
    city: str = Field(description="Ropar, Mohali, Chandigarh, Ludhiana, Amritsar, Jalandhar, Patiala or Bathinda")
    loan_purpose: str = Field(description="smartphone, two_wheeler, home_appliance, wedding, education, "
                                          "agri_equipment or business")


def load_champion():
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion").version
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")
    with lock:
        state.update(model=model, version=version)
    print(f"Loaded {MODEL_NAME} version {version} (@champion). Dukaan khul gayi! (Shop is open.)")
    return version


@asynccontextmanager
async def lifespan(app):
    with closing(sqlite3.connect(DB)) as con, con:
        con.execute("CREATE TABLE IF NOT EXISTS predictions (ts REAL, application_id TEXT, model_version TEXT,"
                    " latency_ms REAL, features TEXT, p_default REAL, decision TEXT)")
    load_champion()
    yield


mlflow.set_tracking_uri(TRACKING_URI)
app = FastAPI(title="SutlejPay Loan Decision API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "version": state["version"]}


@app.post("/predict")
def predict(a: Application):
    t0 = time.perf_counter()
    row = a.model_dump()
    try:
        with lock:
            model, version = state["model"], state["version"]
        out = model.predict(pd.DataFrame([row])[FEATURES]).iloc[0]
    except Exception as e:
        raise HTTPException(500, str(e))
    latency = (time.perf_counter() - t0) * 1000
    counters["requests"] += 1
    counters["latency_ms"] += latency
    counters["approved"] += out["decision"] == "APPROVE"
    with closing(sqlite3.connect(DB)) as con, con:
        con.execute("INSERT INTO predictions VALUES (?,?,?,?,?,?,?)",
                    (time.time(), a.application_id, version, latency, json.dumps({k: row[k] for k in FEATURES}),
                     float(out["p_default"]), out["decision"]))
    return {"application_id": a.application_id, "decision": out["decision"],
            "p_default": float(out["p_default"]), "model_version": version, "latency_ms": round(latency, 1)}


@app.post("/reload")
def reload():
    old = state["version"]
    return {"previous_version": old, "current_version": load_champion()}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    n = max(counters["requests"], 1)
    return (f"loan_requests_total {counters['requests']}\n"
            f"loan_latency_ms_avg {counters['latency_ms'] / n:.2f}\n"
            f"loan_approval_rate {counters['approved'] / n:.3f}\n"
            f'model_version_serving{{version="{state["version"]}"}} 1\n')


if __name__ == "__main__":
    print("Starting the SutlejPay API at http://127.0.0.1:8000  (Ctrl+C to stop). Leave this window open.")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
