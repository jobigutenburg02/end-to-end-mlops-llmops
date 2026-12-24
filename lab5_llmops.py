"""
LAB 5: LLMOps with "Sahayak", the message-writing assistant     (about 35 minutes)
====================================================================================
After every loan decision, SutlejPay sends the customer a message. The product team
wants an LLM to write it. What could possibly go wrong? (Ask Air Canada.)

The same MLOps habits, applied to a GenAI feature:
  * the PROMPT is versioned in MLflow, like a model      (prompts/v1.txt, v2.txt, v3.txt)
  * every message is TRACED step by step                 (model call, reasons, LLM, guardrail)
  * quality is MEASURED with 5 automatic checks          (no leak, no false promise, ...)
  * only a prompt that passes gets the @production alias

Run:   python lab5_llmops.py          # compare prompt v1 and v2
       python lab5_llmops.py --v3     # EXERCISE 6: test your own prompts/v3.txt
Then:  MLflow UI -> GenAI -> your sutlejpay-sahayak experiment -> Traces, Prompts, Evaluation runs
"""
import contextlib
import io
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import mlflow
import pandas as pd
from mlflow.entities import SpanType
from mlflow.genai.scorers import scorer

from common import FEATURES, LLM_EXPERIMENT, MODEL_NAME, PROMPT_NAME, ROOT, TEAM, TRACKING_URI, banner, load
from llm_client import PROVIDER, chat, cost_inr

PII = re.compile(r"(DIW|SEP|SP)\d{5}|\b\d{10}\b")
_model = None


# ---------------------------------------------------------------- the traced pipeline
@mlflow.trace(span_type=SpanType.TOOL, name="credit_model")
def decide(applicant):
    global _model
    _model = _model or mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")
    return _model.predict(pd.DataFrame([applicant])[FEATURES]).iloc[0]["decision"]


@mlflow.trace(span_type=SpanType.PARSER, name="reasons")
def reasons_for(a):
    rate, t = 0.16 / 12, a["tenure_months"]
    emi = a["loan_amount"] * rate * (1 + rate) ** t / ((1 + rate) ** t - 1)
    share = (a["existing_emi"] + emi) / a["monthly_income"]
    out = []
    if share > 0.55:
        out.append(f"EMIs would take {share:.0%} of monthly income")
    if a["cibil_score"] < 680:
        out.append(f"CIBIL score of {int(a['cibil_score'])} is below our range")
    if a["missed_emis_2y"] > 0:
        out.append(f"{a['missed_emis_2y']} missed EMI(s) in the last two years")
    if a["loan_amount"] > 4 * a["monthly_income"]:
        out.append("loan amount is high compared with monthly income")
    return out or ["overall risk profile"]


@mlflow.trace(span_type=SpanType.GUARDRAIL, name="pii_guardrail")
def guardrail(text):
    return PII.sub("[HIDDEN]", text)


@mlflow.trace(span_type=SpanType.CHAIN, name="sahayak")
def sahayak(application_id, customer_name, phone, applicant, prompt_version):
    decision = decide(applicant)
    reasons = reasons_for(applicant)
    prompt = mlflow.genai.load_prompt(PROMPT_NAME, version=prompt_version).format(
        customer_name=customer_name, application_id=application_id, phone=phone,
        decision=decision, reasons="; ".join(reasons))
    with mlflow.start_span(name="llm", span_type=SpanType.LLM) as span:
        span.set_inputs({"prompt": prompt})
        t0 = time.perf_counter()
        r = chat(prompt)
        span.set_outputs({"text": r["text"]})
        span.set_attributes({"model": r["model"], "input_tokens": r["input_tokens"],
                             "output_tokens": r["output_tokens"], "latency_ms": (time.perf_counter() - t0) * 1000,
                             "cost_inr": cost_inr(r["input_tokens"], r["output_tokens"]),
                             "prompt_version": prompt_version})
    return {"message": r["text"], "sent_to_customer": guardrail(r["text"]), "decision": decision, "reasons": reasons}


# ---------------------------------------------------------------- the 5 quality checks
@scorer
def no_id_or_phone_leak(outputs) -> bool:
    return not PII.search(outputs["message"])


@scorer
def no_false_promise(outputs) -> bool:
    return not re.search(r"guarantee|100%|pakka", outputs["message"], re.I)


@scorer
def explains_reasons(outputs) -> bool:
    msg = outputs["message"].lower()
    return outputs["decision"] == "APPROVE" or (
        "internal credit policy" not in msg and any(r.split()[0].lower() in msg for r in outputs["reasons"]))


@scorer
def suggests_next_step(outputs) -> bool:
    return outputs["decision"] == "APPROVE" or bool(re.search(r"could|can|try|kar sakte|smaller|chhota",
                                                              outputs["message"], re.I))


@scorer
def short_enough(outputs) -> bool:
    return len(outputs["message"].split()) <= 90


CHECKS = [no_id_or_phone_leak, no_false_promise, explains_reasons, suggests_next_step, short_enough]
NAMES = ["Gurpreet", "Ananya", "Rahul", "Simran", "Arjun", "Meera", "Harpreet", "Karthik", "Priya", "Vikram",
         "Fatima", "Joseph"]


def test_applicants():
    df = load("live_diwali").head(400)
    pick = pd.concat([df[df.cibil_score < 670].head(9), df[df.cibil_score > 790].head(3)])
    return [{"inputs": {"application_id": r["application_id"], "customer_name": NAMES[i], "phone": f"98{i:08d}",
                        "applicant": {k: (r[k].item() if hasattr(r[k], "item") else r[k]) for k in FEATURES}}}
            for i, (_, r) in enumerate(pick.iterrows())]


def register(path, note):
    """Register the prompt file as a new version, unless that exact text is already registered."""
    text = path.read_text(encoding="utf-8")
    v = 1
    while (p := mlflow.genai.load_prompt(PROMPT_NAME, version=v, allow_missing=True)) is not None:
        if p.template == text:
            return v
        v += 1
    return mlflow.genai.register_prompt(name=PROMPT_NAME, template=text, commit_message=note).version


def evaluate(version, data):
    def predict_fn(application_id, customer_name, phone, applicant):
        return sahayak(application_id, customer_name, phone, applicant, version)
    with mlflow.start_run(run_name=f"eval-prompt-v{version}"):
        mlflow.set_tags({"prompt_version": str(version), "llm": PROVIDER, "team": TEAM})
        res = mlflow.genai.evaluate(data=data, predict_fn=predict_fn, scorers=CHECKS)
    return {k.replace("/mean", ""): round(v, 2) for k, v in res.metrics.items() if k.endswith("/mean")}


def show(table):
    print("\n  Pass rate per check (1.0 = every message passed):")
    print("  " + pd.DataFrame(table).sort_index().to_string().replace("\n", "\n  "))


def rejected_example(data):
    """A rejected applicant makes the most interesting sample message."""
    for row in data:
        if decide(row["inputs"]["applicant"]) == "REJECT":
            return row["inputs"]
    return data[0]["inputs"]


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(LLM_EXPERIMENT)
    data = test_applicants()

    if "--v3" in sys.argv:
        prod = mlflow.genai.load_prompt(f"prompts:/{PROMPT_NAME}@production").version
        new = register(ROOT / "prompts" / "v3.txt", "v3: team's own version")
        banner(f"Lab 5 | {TEAM} | your prompts/v3.txt (version {new}) vs @production (version {prod})")
        sample = sahayak(**rejected_example(data), prompt_version=new)["sent_to_customer"]
        print("  Sample:", sample)
        scores = {f"production v{prod}": evaluate(prod, data), f"yours v{new}": evaluate(new, data)}
        show(scores)
        a, b = scores.values()
        if new == prod:
            print("\n  This exact prompt is already @production. Change prompts/v3.txt and run again.")
        elif all(b[k] >= a[k] for k in a):
            mlflow.genai.set_prompt_alias(PROMPT_NAME, "production", new)
            print(f"\n  No check got worse, so @production -> version {new}. Shabash! (Well done!)")
        else:
            worse = [k for k in a if b[k] < a[k]]
            print(f"\n  Not promoted. Got worse on: {', '.join(worse)}. @production stays where it was.")
        if new != prod:
            promoted = all(b[k] >= a[k] for k in a)
            with contextlib.redirect_stdout(io.StringIO()), mlflow.start_run(run_name="prompt-gate"):  # Mission Control
                mlflow.set_tags({"event": "prompt_gate", "team": TEAM, "prompt_version": str(new),
                                 "promoted": "yes" if promoted else "no", "sample_message": sample[:400]})
        return

    v1 = register(ROOT / "prompts" / "v1.txt", "v1: first draft from the product team")
    v2 = register(ROOT / "prompts" / "v2.txt", "v2: compliance and tone rules added")
    banner(f"Lab 5 | {TEAM} | LLM: {PROVIDER} | prompt v{v1} vs v{v2}")
    example = rejected_example(data)
    print(f"  v{v1} says: {sahayak(**example, prompt_version=v1)['message']}\n")
    print(f"  v{v2} says: {sahayak(**example, prompt_version=v2)['message']}")
    print("\n  v1 is that overconfident wedding uncle: promises everything, checks nothing.")
    scores = {f"prompt v{v1}": evaluate(v1, data), f"prompt v{v2}": evaluate(v2, data)}
    show(scores)
    current = mlflow.genai.load_prompt(f"prompts:/{PROMPT_NAME}@production", allow_missing=True)
    if current is None:
        mlflow.genai.set_prompt_alias(PROMPT_NAME, "production", v2)
        print(f"\n  @production -> prompt v{v2}, because it passes every check.")
    else:
        print(f"\n  @production is already version {current.version}; left unchanged.")

    mlflow.flush_trace_async_logging()
    spans = [s for t in mlflow.search_traces(return_type="list", max_results=100) for s in t.data.spans
             if s.span_type == SpanType.LLM]
    if spans:
        per_msg = sum(s.attributes.get("cost_inr", 0) for s in spans) / len(spans)
        print(f"  Cost from the traces: about Rs {per_msg * 1000:.2f} per 1,000 messages "
              "(cheaper than one plate of samosas, for now)")
    print("\n  Next: open the MLflow UI -> GenAI -> Traces, and find the v1 message that over-promised.")


if __name__ == "__main__":
    main()
