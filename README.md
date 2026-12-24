# From Notebook to Production: An MLOps + LLMOps Pipeline with MLflow
**IIT Ropar workshop · hands-on lab kit · Speaker: Murari Ramuka, AI Tech Strategist, Microsoft**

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

---

## Setup (before the workshop, about 10 minutes)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate        Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python data/generate_data.py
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
| 4 · Monitor & fix | `python lab4_monitor.py` → `python lab3_traffic.py diwali` → `python lab4_monitor.py --last 400` → `python lab4_respond.py retrain` → `promote` → `rollback` | Exercise 4: guess the drift before you look; time your rollback |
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
