"""
LAB 2: Register the champion                                  (about 20 minutes)
====================================================================================
Lab 1 gave us many runs. Production needs ONE model it can trust.
The Model Registry gives every approved model a version number, a description and
an alias. Think of it as the model's Aadhaar card: one ID, all details, no confusion.

Production will always load  models:/<model name>@champion
so changing the live model later is just moving that alias. No redeploy.

Run:   python lab2_register.py
Then:  MLflow UI -> Models -> your model. Find version 1 and the @champion alias.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import mlflow
from mlflow import MlflowClient

from common import EXPERIMENT, MODEL_NAME, TEAM, TRACKING_URI, banner


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT)
    if exp is None:
        sys.exit("No experiments yet. Run lab1_track.py first.")

    runs = client.search_runs([exp.experiment_id], filter_string="tags.stage = 'experiment'",
                              order_by=["metrics.business_cost_lakh ASC"], max_results=10)
    banner(f"Lab 2 | {TEAM} | leaderboard by rupees lost (lower is better)")
    for i, r in enumerate(runs, 1):
        print(f"  {i}. {r.data.tags['mlflow.runName']:22s} Rs {r.data.metrics['business_cost_lakh']:>7} lakh"
              f"   AUC {r.data.metrics['auc']:.3f}")

    best = runs[0]
    m = best.data.metrics
    version = mlflow.register_model(best.data.tags["model_uri"], MODEL_NAME,
                                    tags={"team": TEAM, "validated": "yes",
                                          "business_cost_lakh": str(m["business_cost_lakh"]),
                                          "threshold": str(m["best_threshold"])}).version

    client.update_registered_model(MODEL_NAME, description=(
        "Decides APPROVE or REJECT for SutlejPay personal loans up to Rs 15 lakh. "
        f"Owner: {TEAM}. Not for home loans or business loans above Rs 15 lakh."))
    client.update_model_version(MODEL_NAME, version, description=(
        f"{best.data.tags['mlflow.runName']} | AUC {m['auc']:.3f} | threshold {m['best_threshold']} | "
        f"test cost Rs {m['business_cost_lakh']} lakh | approves {m['approval_rate']:.0%} of applicants"))
    client.set_registered_model_alias(MODEL_NAME, "champion", version)

    print(f"\n  Registered '{MODEL_NAME}' version {version} and pointed @champion at it.")
    print("  Model ka Aadhaar card ban gaya! (The model has its ID card.)")
    print("\n  EXERCISE 2 (in the MLflow UI): open your model, click version 1, and add a tag")
    print("  'reviewed_by' = your name. Congratulations, you are now a model risk reviewer.")
    print("\n  Next: in a NEW window run  python lab3_serve.py  and leave it running.")


if __name__ == "__main__":
    main()
