"""
Generate synthetic loan applications for SutlejPay, a fictional digital lender in Punjab.

Creates three files in data/:
  loans_train.csv         past applications with known outcomes (Jan - Aug 2026)
  loans_live_normal.csv   live applications in a normal month (September)
  loans_live_diwali.csv   live applications during the Diwali rush (October - November)

The Diwali file has DATA drift (more smartphones, two-wheelers and home appliances,
more gig-worker and first-time borrowers) and CONCEPT drift (the same kind of
applicant now misses EMIs more often). Lab 4 is about spotting and fixing this.

Run:  python data/generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent

CITIES = ["Ropar", "Mohali", "Chandigarh", "Ludhiana", "Amritsar", "Jalandhar", "Patiala", "Bathinda"]
CITY_P = [0.10, 0.14, 0.16, 0.18, 0.13, 0.11, 0.10, 0.08]
BIG_CITY = {"Chandigarh", "Mohali", "Ludhiana"}

OCCUPATIONS = ["salaried", "small_business", "gig_worker", "farmer"]
PURPOSES = ["smartphone", "two_wheeler", "home_appliance", "wedding", "education", "agri_equipment", "business"]


def make_applicants(n, rng, diwali=False):
    occ = rng.choice(OCCUPATIONS, size=n, p=[0.36, 0.22, 0.30, 0.12] if diwali else [0.48, 0.22, 0.14, 0.16])
    city = rng.choice(CITIES, size=n, p=CITY_P)
    age = rng.integers(21, 61, size=n)

    base = rng.lognormal(mean=np.log(38000), sigma=0.45, size=n)
    occ_mult = pd.Series(occ).map({"salaried": 1.2, "small_business": 1.1, "gig_worker": 0.7, "farmer": 0.85}).to_numpy()
    monthly_income = np.round(base * occ_mult * np.where(np.isin(city, list(BIG_CITY)), 1.2, 1.0), -2)

    if diwali:
        purpose_p = [0.30, 0.25, 0.22, 0.06, 0.05, 0.04, 0.08]
    else:
        purpose_p = [0.12, 0.14, 0.10, 0.16, 0.14, 0.12, 0.22]
    purpose = rng.choice(PURPOSES, size=n, p=purpose_p)
    size = pd.Series(purpose).map({"smartphone": 0.9, "two_wheeler": 2.2, "home_appliance": 1.3, "wedding": 4.5,
                                   "education": 3.5, "agri_equipment": 4.0, "business": 3.8}).to_numpy()
    festive_upgrade = 1.8 if diwali else 1.0  # premium phones, bigger bikes, "ek hi baar toh lena hai"
    loan_amount = np.clip(np.round(monthly_income * size * festive_upgrade * rng.lognormal(0, 0.35, n), -3),
                          10000, 1500000)
    tenure_months = rng.choice([6, 9, 12, 18, 24, 36, 48], size=n)

    first_time = rng.random(n) < (0.35 if diwali else 0.15)  # thin credit file
    cibil_score = np.where(first_time, rng.normal(650, 40, n), rng.normal(740, 55, n)).clip(300, 900).round()
    existing_emi = np.round(monthly_income * rng.beta(2, 6, n) * (rng.random(n) < 0.6), -2)
    missed_emis_2y = rng.choice([0, 1, 2, 3], size=n, p=[0.80, 0.12, 0.05, 0.03])

    return pd.DataFrame({
        "age": age, "monthly_income": monthly_income, "loan_amount": loan_amount,
        "tenure_months": tenure_months, "cibil_score": cibil_score, "existing_emi": existing_emi,
        "missed_emis_2y": missed_emis_2y, "occupation": occ, "city": city, "loan_purpose": purpose,
    })


def default_probability(df, diwali=False):
    rate = 0.16 / 12
    t = df["tenure_months"]
    new_emi = df["loan_amount"] * rate * (1 + rate) ** t / ((1 + rate) ** t - 1)
    foir = (df["existing_emi"] + new_emi) / df["monthly_income"]  # share of income going to EMIs
    z = (-2.5 + 2.2 * (foir - 0.45) - 0.012 * (df["cibil_score"] - 720) + 0.8 * df["missed_emis_2y"]
         + df["occupation"].map({"salaried": 0.0, "small_business": 0.25, "gig_worker": 0.55, "farmer": 0.35})
         - 0.01 * (df["age"] - 35))
    if diwali:
        # Concept drift: impulse festive purchases by gig workers go bad more often.
        impulse = df["loan_purpose"].isin(["smartphone", "home_appliance"]) & (df["occupation"] == "gig_worker")
        z = z + 0.9 * impulse + 0.45
    return 1 / (1 + np.exp(-z))


def build(n, seed, diwali, start, end, prefix):
    rng = np.random.default_rng(seed)
    df = make_applicants(n, rng, diwali)
    df["defaulted"] = (rng.random(n) < default_probability(df, diwali)).astype(int)
    lo, hi = pd.Timestamp(start).value // 10**9, pd.Timestamp(end).value // 10**9
    df.insert(0, "application_date", pd.to_datetime(rng.integers(lo, hi, n), unit="s").date)
    df.insert(0, "application_id", [f"{prefix}{i:05d}" for i in range(n)])
    return df.sort_values("application_date").reset_index(drop=True)


if __name__ == "__main__":
    sets = {"train": build(12000, 7, False, "2026-01-01", "2026-08-31", "SP"),
            "live_normal": build(1500, 11, False, "2026-09-01", "2026-09-30", "SEP"),
            "live_diwali": build(1500, 23, True, "2026-10-10", "2026-11-15", "DIW")}
    for name, d in sets.items():
        d.to_csv(OUT / f"loans_{name}.csv", index=False)
        print(f"{name:12s} rows={len(d):6d}  default rate={d.defaulted.mean():.1%}  "
              f"median loan=Rs {d.loan_amount.median():,.0f}  gig workers={(d.occupation == 'gig_worker').mean():.0%}")
