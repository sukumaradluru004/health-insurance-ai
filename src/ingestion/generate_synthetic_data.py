"""
src/ingestion/generate_synthetic_data.py
Generates HIPAA-safe synthetic health insurance data for demos and testing.
"""

import pandas as pd
import numpy as np
from faker import Faker
import json
import os
from datetime import datetime, timedelta
import random

fake = Faker()
np.random.seed(42)
random.seed(42)

OUTPUT_DIR = "data/synthetic"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DIAGNOSIS_CODES = ["I10", "E11", "J45", "M54", "K21", "F32", "I25", "N18", "C50", "G43"]
PROCEDURE_CODES = ["99213", "99214", "99232", "71046", "93000", "80053", "36415", "99283"]
PROVIDERS      = [f"PROV_{i:04d}" for i in range(1, 201)]
PLAN_TYPES     = ["Bronze", "Silver", "Gold", "Platinum"]
STATES         = ["CA", "TX", "FL", "NY", "IL", "PA", "OH", "GA", "NC", "MI"]


def generate_claims(n: int = 5000) -> pd.DataFrame:
    """Generate synthetic insurance claims records."""
    records = []
    for _ in range(n):
        claim_date = fake.date_between(start_date="-2y", end_date="today")
        is_fraud   = np.random.choice([0, 1], p=[0.93, 0.07])
        base_amt   = np.random.lognormal(mean=7.5, sigma=1.2)
        if is_fraud:
            base_amt *= np.random.uniform(2.5, 6.0)

        records.append({
            "claim_id"          : fake.uuid4(),
            "member_id"         : f"MBR_{np.random.randint(1000, 9999)}",
            "provider_id"       : random.choice(PROVIDERS),
            "claim_date"        : claim_date,
            "diagnosis_code"    : random.choice(DIAGNOSIS_CODES),
            "procedure_code"    : random.choice(PROCEDURE_CODES),
            "claim_amount"      : round(base_amt, 2),
            "approved_amount"   : round(base_amt * np.random.uniform(0.6, 1.0), 2),
            "claim_status"      : np.random.choice(["Approved", "Denied", "Pending"], p=[0.72, 0.18, 0.10]),
            "state"             : random.choice(STATES),
            "claim_frequency_30d": np.random.randint(1, 20 if is_fraud else 5),
            "is_fraud"          : is_fraud,
        })
    return pd.DataFrame(records)


def generate_members(n: int = 2000) -> pd.DataFrame:
    """Generate synthetic insurance member profiles."""
    records = []
    for _ in range(n):
        age           = np.random.randint(18, 85)
        chronic_count = np.random.poisson(0.8 if age > 50 else 0.2)
        bmi           = round(np.random.normal(27.5, 5.5), 1)
        risk_score    = round(
            0.01 * age + 0.05 * chronic_count + 0.02 * max(bmi - 25, 0)
            + np.random.normal(0, 0.05), 3
        )
        records.append({
            "member_id"           : f"MBR_{np.random.randint(1000, 9999)}",
            "age"                 : age,
            "gender"              : random.choice(["M", "F", "Other"]),
            "state"               : random.choice(STATES),
            "plan_type"           : random.choice(PLAN_TYPES),
            "bmi"                 : bmi,
            "smoker"              : np.random.choice([0, 1], p=[0.82, 0.18]),
            "chronic_conditions"  : chronic_count,
            "prior_rejections"    : np.random.poisson(0.3),
            "member_since_years"  : round(np.random.exponential(4), 1),
            "risk_score"          : np.clip(risk_score, 0, 1),
            "high_risk_flag"      : int(risk_score > 0.6),
        })
    return pd.DataFrame(records)


def generate_clinical_notes(n: int = 500) -> pd.DataFrame:
    """Generate synthetic clinical note snippets for NLP tasks."""
    conditions    = ["hypertension", "type 2 diabetes", "asthma", "chronic back pain", "depression"]
    medications   = ["metformin", "lisinopril", "albuterol", "atorvastatin", "sertraline"]
    outcomes      = ["stable", "improving", "requires follow-up", "referred to specialist", "hospitalized"]
    sentiments    = ["satisfied", "frustrated", "neutral", "confused", "appreciative"]

    records = []
    for _ in range(n):
        condition  = random.choice(conditions)
        medication = random.choice(medications)
        outcome    = random.choice(outcomes)
        note = (
            f"Patient presents with {condition}. "
            f"Currently prescribed {medication}. "
            f"Vitals within normal limits. "
            f"Patient reports {random.choice(['mild', 'moderate', 'severe'])} symptoms. "
            f"Assessment: {outcome}. "
            f"Patient appears {random.choice(sentiments)} with current care plan."
        )
        records.append({
            "note_id"          : fake.uuid4(),
            "member_id"        : f"MBR_{np.random.randint(1000, 9999)}",
            "note_date"        : fake.date_between(start_date="-1y", end_date="today"),
            "clinical_note"    : note,
            "diagnosis_label"  : condition,
            "outcome_label"    : outcome,
            "sentiment_label"  : random.choice(["positive", "neutral", "negative"]),
        })
    return pd.DataFrame(records)


def generate_recommendations(n: int = 1000) -> pd.DataFrame:
    """Generate synthetic plan interaction data for recommendation engine."""
    records = []
    for _ in range(n):
        records.append({
            "member_id"     : f"MBR_{np.random.randint(1000, 9999)}",
            "plan_viewed"   : random.choice(PLAN_TYPES),
            "plan_purchased": random.choice(PLAN_TYPES),
            "rating"        : round(np.random.uniform(1, 5), 1),
            "age_group"     : random.choice(["18-30", "31-45", "46-60", "60+"]),
            "income_band"   : random.choice(["Low", "Medium", "High"]),
            "click_through" : np.random.choice([0, 1], p=[0.65, 0.35]),
        })
    return pd.DataFrame(records)


if __name__ == "__main__":
    print("Generating synthetic datasets...")

    claims = generate_claims(5000)
    claims.to_csv(f"{OUTPUT_DIR}/claims.csv", index=False)
    print(f"  Claims:          {len(claims):,} rows → {OUTPUT_DIR}/claims.csv")

    members = generate_members(2000)
    members.to_csv(f"{OUTPUT_DIR}/members.csv", index=False)
    print(f"  Members:         {len(members):,} rows → {OUTPUT_DIR}/members.csv")

    notes = generate_clinical_notes(500)
    notes.to_csv(f"{OUTPUT_DIR}/clinical_notes.csv", index=False)
    print(f"  Clinical notes:  {len(notes):,} rows → {OUTPUT_DIR}/clinical_notes.csv")

    recs = generate_recommendations(1000)
    recs.to_csv(f"{OUTPUT_DIR}/recommendations.csv", index=False)
    print(f"  Recommendations: {len(recs):,} rows → {OUTPUT_DIR}/recommendations.csv")

    meta = {
        "generated_at"   : datetime.utcnow().isoformat(),
        "compliance_note": "All data is fully synthetic. No real PHI used.",
        "datasets"       : {
            "claims"         : len(claims),
            "members"        : len(members),
            "clinical_notes" : len(notes),
            "recommendations": len(recs),
        },
    }
    with open(f"{OUTPUT_DIR}/metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("\nAll datasets generated successfully.")
    print(f"Metadata saved to {OUTPUT_DIR}/metadata.json")
