# From Notebook to Production: An MLOps + LLMOps Pipeline with MLflow

## Project Overview

This project demonstrates an end-to-end **Machine Learning Operations (MLOps) and Large Language Model Operations (LLMOps) pipeline** built using Python and MLflow.

Developed as part of an IIT Ropar hands-on workshop, the project simulates a digital lending platform called SutlejPay, demonstrating how machine learning models can be tracked, registered, deployed, monitored, and improved through a structured lifecycle.

The project also implements an LLM-powered customer communication assistant, Sahayak, with prompt versioning, automated quality evaluation, and safeguards against unsupported loan approval promises.

### Key Features

- **Experiment Tracking:** Track machine learning experiments and compare model performance using MLflow.
- **Model Registry:** Register selected models and manage production model versions using aliases.
- **Model Serving:** Deploy a loan-decision API and simulate customer loan applications.
- **Drift Monitoring:** Monitor changing data distributions using Population Stability Index (PSI).
- **Model Lifecycle Management:** Evaluate challengers and demonstrate model promotion and rollback.
- **LLMOps:** Version prompts, evaluate LLM responses, and apply automated quality gates.
- **Responsible AI Guardrails:** Check for unsupported approval promises and prevent exposure of application IDs and phone numbers in generated messages.

### Tech Stack

Python · MLflow · Scikit-learn · REST API · Machine Learning · LLMOps · Prompt Engineering · Model Monitoring · Git

## Architecture

The workshop follows a complete model lifecycle, from experiment tracking to serving, monitoring, and response.

```mermaid
flowchart TD
    A["Synthetic loan data"] --> B["Model training & experiments"]
    B --> C["MLflow Tracking"]
    C --> D["Model Registry"]
    D --> E["Champion model alias"]
    E --> F["Loan decision API"]
    G["Normal / Diwali traffic"] --> F
    F --> H["Predictions & monitoring"]
    H --> I["Data drift analysis (PSI)"]
    I --> J["Challenger evaluation"]
    J --> K["Promote or rollback"]
    L["Prompt versions"] --> M["Sahayak assistant"]
    M --> N["LLMOps quality evaluation"]
    N --> O["Quality gate"]
```

## Project Screenshots

### MLflow Experiment Tracking

![MLflow Experiment Tracking](screenshots/mlflow-experiments.png)

### Model Confusion Matrices

The following confusion matrices show the classification performance of the three candidate models evaluated during training.

#### Random Forest
![Confusion Matrix — Random Forest](screenshots/confusion-matrix-1.png)

#### Gradient Boosting
![Confusion Matrix — Gradient Boosting](screenshots/confusion-matrix-2.png)

#### Logistic Regression
![Confusion Matrix — Logistic Regression](screenshots/confusion-matrix-3.png)

### Model Monitoring — Drift Detection

The monitoring pipeline evaluated **400 loan decisions** and detected significant drift in `loan_purpose` (PSI 0.707).

| Feature | PSI | Status |
|---|---:|---|
| loan_purpose | 0.707 | DRIFTED |
| occupation | 0.142 | WATCH |
| cibil_score | 0.075 | STABLE |
| loan_amount | 0.053 | STABLE |
| age | 0.041 | STABLE |
| existing_emi | 0.023 | STABLE |
| city | 0.018 | STABLE |
| tenure_months | 0.005 | STABLE |
| monthly_income | 0.005 | STABLE |
| missed_emis_2y | 0.002 | STABLE |

**Key finding:** `loan_purpose` has significant distribution drift and requires investigation.

This demonstrates how the pipeline monitors changes in applicant data and raises alerts when drift is detected.

### MLflow Model Registry

The best-performing credit-risk model is registered in MLflow, with the `champion` alias identifying the selected model version.

![MLflow Model Registry](screenshots/model-registry.png)

### Loan Prediction API

The credit-risk model is served through a FastAPI application, allowing loan applications to be submitted and evaluated through an API.

![Loan API Documentation](screenshots/loan-api.png)

### Sample Loan Prediction

Example response from the deployed loan prediction API.

![Loan Prediction](screenshots/loan-prediction.png)

## End-to-End Workflow

1. **Track:** Train and compare credit-risk models with MLflow.
2. **Register:** Register a selected model and assign the `@champion` alias.
3. **Serve:** Expose loan decisions through an API and simulate application traffic.
4. **Monitor:** Compare normal and simulated Diwali traffic, inspect drift, and evaluate a challenger before promotion or rollback.
5. **Evaluate prompts:** Run Sahayak prompt versions through automated response-quality checks before promotion.

## Implementation Highlights

- Experiment tracking and model registration with MLflow.
- Model serving through a Python REST API.
- Population Stability Index (PSI) for monitoring changes in incoming data.
- Model lifecycle exercises covering challenger evaluation, promotion, and rollback.
- Prompt versioning and automated checks for response explanations, unsupported approval promises, sensitive identifier leakage, response length, and next-step guidance.

## LLMOps Evaluation — Sahayak

MLflow GenAI evaluates prompt versions using five automated checks:

- PII leakage
- False promises
- Explanation quality
- Next-step guidance
- Response length

![LLMOps evaluation results](screenshots/llmops-evaluation.png)

In this workshop run, prompt v2 and v3 achieved 1.00 pass rates across all five checks on 12 synthetic applicants. Prompt v3 was promoted to `@production`. These are workshop evaluation results, not a claim of production performance.

## Repository Structure

```text
.
├── data/
│   └── generate_data.py
├── prompts/
│   ├── v1.txt
│   ├── v2.txt
│   └── v3.txt
├── screenshots/       # Project screenshots and monitoring report
├── src/               # Shared utilities, credit model, and LLM client
├── lab1_track.py      # Experiment tracking
├── lab2_register.py   # Model registration
├── lab3_serve.py      # Loan decision API
├── lab3_traffic.py    # Traffic simulation
├── lab4_monitor.py    # Drift monitoring
├── lab4_respond.py    # Model response actions
├── lab5_llmops.py     # Prompt evaluation workflow
├── start_mlflow.py
├── setup_check.py
├── reset.py
├── workshop_config.txt
├── mission_control.py
├── my_application.py
├── requirements.txt
└── README.md
```

## Scope and Limitations

- SutlejPay, its applicants, and the workshop datasets are fictional and synthetic.
- This repository is an educational workshop project, not a real lending or credit-scoring service.
- The default LLM provider is `mock`, so Lab 5 can run without an API key. Real LLM providers are optional.
- Results depend on the synthetic data, configuration, and environment used for each run.

---

## Setup (before the workshop, about 10 minutes)

```bash
git clone https://github.com/jobigutenburg02/end-to-end-mlops-llmops.git
cd end-to-end-mlops-llmops

python -m venv .venv
# Windows: .venv\Scripts\activate        Mac/Linux: source .venv/bin/activate

pip install -r requirements.txt
python data/generate_data.py
python setup_check.py
```
Open `workshop_config.txt` and choose a team name (e.g. `team = team-samosa`).

## The three windows

| Window | Command | What to do with it |
|---|---|---|
| 1 | `python start_mlflow.py` | Start it and leave it alone (MLflow at http://127.0.0.1:5000) |
| 2 | `python lab3_serve.py` | From Lab 3 onwards: start it and leave it alone (API at http://127.0.0.1:8000) |
| 3 | everything else | Your working window |

Activate the virtual environment in every window. Check you are ready: `python setup_check.py`

## The labs

| Lab | Run (in window 3) | Your exercise |
|---|---|---|
| 1 · Track | `python lab1_track.py` | Exercise 1: un-comment "padosi ka model" and run again |
| 2 · Register | `python lab2_register.py` | Exercise 2: add a `reviewed_by` tag in the MLflow UI |
| 3 · Deploy | window 2: `python lab3_serve.py`, then `python lab3_traffic.py normal` | Exercise 3: edit and run `python my_application.py` |
| 4 · Monitor & fix | `python lab4_monitor.py` → `python lab3_traffic.py diwali` → `python lab4_monitor.py --last 400` → `python lab4_respond.py retrain` → `python lab4_respond.py promote` → `python lab4_respond.py rollback` | Exercise 4: guess the drift before you look; time your rollback |
| 5 · LLMOps | `python lab5_llmops.py`, then `python lab5_llmops.py --v3` | Exercise 6: make `prompts/v3.txt` Hinglish, then play villain |

In the MLflow UI, click **Model training** (top left) for Labs 1–4 and **GenAI** for Lab 5.

## Using a real LLM in Lab 5 (optional)
Edit `workshop_config.txt`: set `llm_provider = openai` with `llm_model` and `llm_api_key` (any OpenAI-compatible
service; add `llm_base_url` for Gemini, Groq and others), or `llm_provider = ollama` with `llm_model = llama3.2`
for a free local model. For the OpenAI route also run `pip install openai`.

## Shared server (facilitator)
Run `python start_mlflow.py --shared` on one machine, and give everyone its address for
`mlflow_server = http://<that-ip>:5000` in their `workshop_config.txt`. Every team then appears on one leaderboard.

## Mission Control (facilitator, on the projector)
With the shared server running, open a second window and run `python mission_control.py`, then open
`http://127.0.0.1:8050` and press F11. It reads the shared server every 4 seconds and shows each team's progress,
loan decisions served, drift alerts, promotions, rollback times, live commentary, award leaders and the Sahayak wall
(Hinglish messages that passed the gate). Add `?wall=off` to the address to hide the wall. Teams do nothing extra:
the lab scripts log every event. `lab3_traffic.py` also shows a live ticker of decisions in each team's own terminal.

## Troubleshooting
| Problem | Fix |
|---|---|
| `[FIX] MLflow server` in setup_check | Window 1 is not running `python start_mlflow.py` |
| Port 5000 busy (Mac) | Turn off AirPlay Receiver in System Settings, or ask a mentor |
| No runs in the UI | Click **Model training**; check the team name in `workshop_config.txt` |
| "Cannot reach the API" | Window 2 is not running `python lab3_serve.py` |
| Want a clean start | Stop windows 1 and 2, run `python reset.py`, start again from Lab 1 |

SutlejPay, its customers and its data are fictional and synthetic.
