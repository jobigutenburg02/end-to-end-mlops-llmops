"""
LAB 4b: Fix it without stopping the shop                      (part of Lab 4)
====================================================================================
    python lab4_respond.py retrain    # teach a new model about the Diwali rush -> @challenger
    python lab4_respond.py promote    # challenger wins? make it @champion; API reloads by itself
    python lab4_respond.py rollback   # second thoughts? Ctrl+Z for production, in seconds
"""
import contextlib
import io
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import mlflow
import pandas as pd
import requests
from mlflow import MlflowClient
from sklearn.ensemble import HistGradientBoostingClassifier

from common import EXPERIMENT, FEATURES, MODEL_NAME, MONITOR_EXPERIMENT, SERVICE_URL, TARGET, TEAM, TRACKING_URI, \
    banner, best_threshold, business_cost, lakh, load
from credit_model import log_decision_model, make_pipeline


def cost_of(alias, df):
    out = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{alias}").predict(df[FEATURES])
    return business_cost(df[TARGET], (out["decision"] == "REJECT").astype(float), 0.5, df["loan_amount"])


def tell_api():
    try:
        r = requests.post(f"{SERVICE_URL}/reload", timeout=60).json()
        print(f"  API switched from version {r['previous_version']} to version {r['current_version']}. No downtime.")
    except requests.RequestException:
        print("  (API not running: it will load the new @champion when you start it.)")


def retrain(client):
    diwali = load("live_diwali").sort_values("application_date")
    known, unseen = diwali.iloc[:900], diwali.iloc[900:]   # outcomes known for the first 900 only
    train = pd.concat([load("train"), known, known])          # count recent festive data twice
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="retrain_after_diwali"):
        mlflow.set_tags({"team": TEAM, "stage": "retrain", "reason": "Diwali drift alert"})
        mlflow.log_input(mlflow.data.from_pandas(known, name="loans_diwali_known", targets=TARGET), context="training")
        pipe = make_pipeline(HistGradientBoostingClassifier(learning_rate=0.06, max_iter=300, max_depth=4,
                                                            l2_regularization=1.0, random_state=42))
        pipe.fit(train[FEATURES], train[TARGET])
        threshold, _ = best_threshold(known[TARGET], pipe.predict_proba(known[FEATURES])[:, 1], known["loan_amount"])
        uri = log_decision_model(pipe, threshold, unseen[FEATURES].head(5))
        version = mlflow.register_model(uri, MODEL_NAME, tags={"team": TEAM, "reason": "Diwali drift"}).version
        client.set_registered_model_alias(MODEL_NAME, "challenger", version)
        champ, chall = cost_of("champion", unseen), cost_of("challenger", unseen)
        mlflow.log_metrics({"diwali_test_cost_lakh": lakh(chall), "champion_diwali_test_cost_lakh": lakh(champ)})

    banner(f"Lab 4 | {TEAM} | champion vs challenger on {len(unseen)} Diwali applications neither has seen")
    print(f"  Champion   (old model): Rs {lakh(champ)} lakh lost")
    print(f"  Challenger (version {version}): Rs {lakh(chall)} lakh lost")
    if chall < champ:
        print(f"  Challenger saves Rs {lakh(champ - chall)} lakh. Promote it:  python lab4_respond.py promote")
    else:
        print("  Challenger is not better. Keep the champion and investigate.")


def log_event(name, tags, metrics=None):
    """Record the event in MLflow so the room's Mission Control screen can show it live."""
    mlflow.set_experiment(MONITOR_EXPERIMENT)
    with contextlib.redirect_stdout(io.StringIO()), mlflow.start_run(run_name=name):
        mlflow.set_tags({"event": name, "team": TEAM, **tags})
        if metrics:
            mlflow.log_metrics(metrics)


def promote(client):
    new = client.get_model_version_by_alias(MODEL_NAME, "challenger").version
    old = client.get_model_version_by_alias(MODEL_NAME, "champion").version
    client.set_registered_model_alias(MODEL_NAME, "champion", new)
    client.set_registered_model_alias(MODEL_NAME, "previous-champion", old)
    client.delete_registered_model_alias(MODEL_NAME, "challenger")
    print(f"  @champion moved: version {old} -> version {new}. Badhaai ho! (Congratulations!)")
    tell_api()
    log_event("promote", {"from_version": old, "to_version": new})


def rollback(client):
    t0 = time.time()
    cur = client.get_model_version_by_alias(MODEL_NAME, "champion").version
    prev = client.get_model_version_by_alias(MODEL_NAME, "previous-champion").version
    client.set_registered_model_alias(MODEL_NAME, "champion", prev)
    client.set_registered_model_alias(MODEL_NAME, "previous-champion", cur)
    print(f"  ROLLBACK: @champion moved from version {cur} back to version {prev}.")
    tell_api()
    took = time.time() - t0
    print(f"  Took {took:.1f} seconds. Faster than a Mumbai local's doors closing.")
    log_event("rollback", {"from_version": cur, "to_version": prev}, {"rollback_seconds": took})
    print("  (Run rollback again to switch back.)")


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    if action not in ("retrain", "promote", "rollback"):
        sys.exit("Use:  python lab4_respond.py retrain | promote | rollback")
    mlflow.set_tracking_uri(TRACKING_URI)
    {"retrain": retrain, "promote": promote, "rollback": rollback}[action](MlflowClient())
