"""
LAB 1: Track experiments                                      (about 30 minutes)
====================================================================================
Question from the SutlejPay CEO: "Which model saves us the most money?"
Not "which has the best AUC". Money. In rupees.

This script trains a few models and logs EVERYTHING about each one to MLflow:
settings, scores, the rupee cost of its mistakes, a confusion matrix, the exact
data it learned from, and the model itself. No more "I think I used 0.01 last time?"

Run:   python lab1_track.py
Then:  open http://127.0.0.1:5000 -> Model training -> your experiment -> compare runs
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, recall_score, roc_auc_score

from common import (EXPERIMENT, FEATURES, TARGET, TEAM, TRACKING_URI, banner, best_threshold, business_cost,
                    lakh, load)
from credit_model import log_decision_model, make_pipeline

MODELS = {
    "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "random_forest": RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=20,
                                            n_jobs=-1, random_state=42),
    "gradient_boosting": HistGradientBoostingClassifier(learning_rate=0.06, max_iter=300, max_depth=4,
                                                        l2_regularization=1.0, random_state=42),

    # ------------------------------------------------------------------------------
    # EXERCISE 1: "Padosi ka model" (the neighbour's model). Everyone's neighbour has a
    # kid with fancier coaching. Here is ours: a deep gradient-boosting model.
    # Remove the # from the next line, run again, and see if fancy means better.
    # ------------------------------------------------------------------------------
    # "padosi_ka_model": HistGradientBoostingClassifier(learning_rate=0.1, max_iter=400, random_state=42),
}


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    df = load("train").sort_values("application_date")
    cut = int(len(df) * 0.8)  # learn from Jan-Jun, test on Jul-Aug, like real life
    train, test = df.iloc[:cut], df.iloc[cut:]
    approve_all = business_cost(test[TARGET], [0] * len(test), 0.5, test["loan_amount"])

    banner(f"Lab 1 | {TEAM} | 'approve everyone' would cost Rs {lakh(approve_all)} lakh")
    results = []
    for name, estimator in MODELS.items():
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({"team": TEAM, "stage": "experiment"})
            mlflow.log_input(mlflow.data.from_pandas(train, name="loans_jan_to_jun", targets=TARGET), context="training")
            mlflow.log_param("model_family", name)
            mlflow.log_params({k: v for k, v in estimator.get_params().items() if isinstance(v, (int, float, str))})

            pipe = make_pipeline(estimator).fit(train[FEATURES], train[TARGET])
            p = pipe.predict_proba(test[FEATURES])[:, 1]
            threshold, cost = best_threshold(test[TARGET], p, test["loan_amount"])
            rejected = p >= threshold
            metrics = {"auc": roc_auc_score(test[TARGET], p),
                       "defaulters_caught": recall_score(test[TARGET], rejected),
                       "approval_rate": 1 - rejected.mean(),
                       "best_threshold": threshold,
                       "business_cost_lakh": lakh(cost),
                       "savings_vs_approve_all_lakh": lakh(approve_all - cost)}
            mlflow.log_metrics(metrics)

            fig, ax = plt.subplots(figsize=(4, 4))
            ConfusionMatrixDisplay.from_predictions(test[TARGET], rejected.astype(int), ax=ax, colorbar=False,
                                                    display_labels=["paid EMIs", "stopped paying"])
            ax.set_title(f"{name}")
            mlflow.log_figure(fig, "confusion_matrix.png")
            plt.close(fig)

            mlflow.set_tag("model_uri", log_decision_model(pipe, threshold, test[FEATURES].head(5)))
            results.append((name, metrics))
            print(f"  {name:22s} AUC {metrics['auc']:.3f}   cost Rs {metrics['business_cost_lakh']:>7} lakh")

    best_auc = max(results, key=lambda r: r[1]["auc"])[0]
    cheapest = min(results, key=lambda r: r[1]["business_cost_lakh"])[0]
    print(f"\n  Topper by AUC      : {best_auc}")
    print(f"  Topper by rupees   : {cheapest}")
    if best_auc != cheapest:
        print("  Marks aur paise alag-alag! (Marks and money disagree.) The CEO pays salaries in rupees.")
    print(f"\n  Next: open {TRACKING_URI} and compare the runs. Then run lab2_register.py")


if __name__ == "__main__":
    main()
