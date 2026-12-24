"""
The deployable unit: the trained pipeline plus the business decision threshold,
packaged as one MLflow model. Whoever loads it gets the same APPROVE/REJECT logic
the data scientist validated, not just raw probabilities. You do not need to edit this file.
"""
import mlflow.pyfunc
import pandas as pd

FEATURES = ["age", "monthly_income", "loan_amount", "tenure_months", "cibil_score", "existing_emi",
            "missed_emis_2y", "occupation", "city", "loan_purpose"]


class CreditDecisionModel(mlflow.pyfunc.PythonModel):
    def __init__(self, pipeline, threshold):
        self.pipeline = pipeline
        self.threshold = threshold

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        df = pd.DataFrame(model_input)[FEATURES]
        p = self.pipeline.predict_proba(df)[:, 1]
        return pd.DataFrame({
            "p_default": p.round(4),
            "decision": ["REJECT" if x >= self.threshold else "APPROVE" for x in p],
            "threshold": self.threshold,
        })


def make_pipeline(estimator):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    numeric = FEATURES[:7]
    categorical = FEATURES[7:]
    prep = ColumnTransformer([("num", StandardScaler(), numeric),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)])
    return Pipeline([("prep", prep), ("model", estimator)])


def log_decision_model(pipeline, threshold, sample):
    """Package and log the model to the active MLflow run. Returns the model URI."""
    from pathlib import Path

    from mlflow.models import infer_signature
    model = CreditDecisionModel(pipeline, threshold)
    info = mlflow.pyfunc.log_model(
        name="model", python_model=model, code_paths=[str(Path(__file__))],
        input_example=sample, signature=infer_signature(sample, model.predict(None, sample)),
        pip_requirements=["mlflow", "scikit-learn", "pandas"])
    return info.model_uri
