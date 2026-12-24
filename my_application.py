"""
EXERCISE 3: apply for your own loan!                          (Lab 3, about 10 minutes)
====================================================================================
Diwali is coming and you want a new bike. Fill in YOUR application below
(made-up numbers are fine), then run:

    python my_application.py

Try to answer:
  1. Were you approved? What was your probability of default?
  2. Lower cibil_score to 600, then 550, then 400. Does the risk keep rising?
     (Look closely: it stops rising. Why might a tree-based model do that?)
  3. Put cibil_score back to 760 and set missed_emis_2y to 3. What happens now?
  4. Bonus: find the smallest change to the ORIGINAL application that gets it rejected.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
import requests

from common import SERVICE_URL

my_application = {
    "application_id": "my-diwali-bike",
    "age": 23,
    "monthly_income": 45000,      # rupees per month
    "loan_amount": 110000,        # rupees: a nice new two-wheeler
    "tenure_months": 24,
    "cibil_score": 760,           # 300 to 900
    "existing_emi": 0,            # rupees per month already going to other loans
    "missed_emis_2y": 0,          # missed EMIs in the last two years
    "occupation": "salaried",     # salaried, small_business, gig_worker, farmer
    "city": "Ropar",              # Ropar, Mohali, Chandigarh, Ludhiana, Amritsar, Jalandhar, Patiala, Bathinda
    "loan_purpose": "two_wheeler",  # smartphone, two_wheeler, home_appliance, wedding, education, agri_equipment, business
}

try:
    r = requests.post(f"{SERVICE_URL}/predict", json=my_application, timeout=10)
except requests.RequestException:
    sys.exit("Cannot reach the API. Is  python lab3_serve.py  running in its own window?")
if r.status_code != 200:
    sys.exit(f"The API refused the application (that is input validation doing its job):\n{r.text}")
res = r.json()
verdict = "APPROVED. Mithai is on you!" if res["decision"] == "APPROVE" else "REJECTED. Try the exercises below."
print(f"Decision: {verdict}")
print(f"  Probability of default: {res['p_default']:.1%}   decided by model version {res['model_version']}"
      f" in {res['latency_ms']} ms")
