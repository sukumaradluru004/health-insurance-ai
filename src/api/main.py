"""
src/api/main.py
FastAPI REST API for real-time ML model scoring:
  - Claim approval probability
  - Fraud risk flag
  - Personalised plan recommendations
"""

from fastapi              import FastAPI, HTTPException
from pydantic             import BaseModel, Field
from typing               import List, Optional
import numpy as np
import joblib
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title       = "Health Insurance AI Platform",
    description = "Real-time ML scoring API for claim approval, fraud detection, and plan recommendations.",
    version     = "1.0.0",
    docs_url    = "/docs",
)

MODEL_DIR = "models/saved"

# ------------------------------------------------------------------
# Lazy model loading
# ------------------------------------------------------------------
_models = {}

def get_model(name: str):
    if name not in _models:
        path = os.path.join(MODEL_DIR, f"{name}.pkl")
        if not os.path.exists(path):
            raise HTTPException(status_code=503, detail=f"Model '{name}' not found. Run training first.")
        _models[name] = joblib.load(path)
        logger.info("Loaded model: %s", name)
    return _models[name]


# ------------------------------------------------------------------
# Request / Response Schemas
# ------------------------------------------------------------------
class MemberProfile(BaseModel):
    age                 : int   = Field(..., ge=18, le=100)
    bmi                 : float = Field(..., ge=10.0, le=70.0)
    smoker              : int   = Field(..., ge=0, le=1)
    chronic_conditions  : int   = Field(..., ge=0)
    prior_rejections    : int   = Field(..., ge=0)
    member_since_years  : float = Field(..., ge=0.0)
    risk_score          : float = Field(..., ge=0.0, le=1.0)

class ClaimRecord(BaseModel):
    claim_amount        : float = Field(..., ge=0)
    approved_amount     : float = Field(..., ge=0)
    claim_frequency_30d : int   = Field(..., ge=0)

class RecommendationRequest(BaseModel):
    member_id           : str
    age_group           : str   = Field(..., pattern="^(18-30|31-45|46-60|60\\+)$")
    income_band         : str   = Field(..., pattern="^(Low|Medium|High)$")
    chronic_conditions  : int   = Field(0, ge=0)
    smoker              : int   = Field(0, ge=0, le=1)
    top_n               : int   = Field(3, ge=1, le=4)

class ApprovalResponse(BaseModel):
    approval_probability: float
    high_risk_flag      : int
    recommendation      : str

class FraudResponse(BaseModel):
    fraud_flag          : int
    anomaly_score       : float
    risk_level          : str

class RecommendationResponse(BaseModel):
    member_id           : str
    recommendations     : List[dict]


# ------------------------------------------------------------------
# Health check
# ------------------------------------------------------------------
@app.get("/health", tags=["System"])
def health_check():
    return {"status": "ok", "service": "Health Insurance AI API", "version": "1.0.0"}


# ------------------------------------------------------------------
# Claim Approval Endpoint
# ------------------------------------------------------------------
@app.post("/predict/claim-approval", response_model=ApprovalResponse, tags=["Models"])
def predict_claim_approval(member: MemberProfile):
    """
    Predict claim approval probability and high-risk flag for a member.
    Uses the best trained model (XGBoost / LightGBM).
    """
    artifact = get_model("claim_approval_best")
    model    = artifact["model"]
    features = artifact["features"]

    X = np.array([[
        member.age, member.bmi, member.smoker, member.chronic_conditions,
        member.prior_rejections, member.member_since_years, member.risk_score,
    ]])

    import pandas as pd
    X_df  = pd.DataFrame(X, columns=features)
    proba = model.predict_proba(X_df)[0][1]
    flag  = int(proba > 0.5)

    recommendation = (
        "Auto-approve"           if proba < 0.3  else
        "Manual review required" if proba < 0.65 else
        "Flag for underwriter"
    )

    return ApprovalResponse(
        approval_probability=round(float(proba), 4),
        high_risk_flag=flag,
        recommendation=recommendation,
    )


# ------------------------------------------------------------------
# Fraud Detection Endpoint
# ------------------------------------------------------------------
@app.post("/predict/fraud", response_model=FraudResponse, tags=["Models"])
def predict_fraud(claim: ClaimRecord):
    """
    Score a claim for potential fraud using Isolation Forest + K-Means.
    """
    pipeline = get_model("fraud_model")

    import pandas as pd
    df = pd.DataFrame([{
        "claim_amount"        : claim.claim_amount,
        "approved_amount"     : claim.approved_amount,
        "claim_frequency_30d" : claim.claim_frequency_30d,
    }])

    result        = pipeline.predict(df)
    fraud_flag    = int(result["fraud_flag"].iloc[0])
    anomaly_score = float(result["iso_score"].iloc[0])
    risk_level    = "High" if fraud_flag == 1 else ("Medium" if anomaly_score < 0.05 else "Low")

    return FraudResponse(
        fraud_flag=fraud_flag,
        anomaly_score=round(anomaly_score, 6),
        risk_level=risk_level,
    )


# ------------------------------------------------------------------
# Plan Recommendation Endpoint
# ------------------------------------------------------------------
@app.post("/recommend/plan", response_model=RecommendationResponse, tags=["Models"])
def recommend_plan(req: RecommendationRequest):
    """
    Return personalised insurance plan recommendations for a member.
    Uses hybrid collaborative + content-based filtering.
    """
    engine = get_model("recommendation_engine")
    profile = {
        "age_group"         : req.age_group,
        "income_band"       : req.income_band,
        "chronic_conditions": req.chronic_conditions,
        "smoker"            : req.smoker,
    }
    recommendations = engine.recommend(req.member_id, profile, top_n=req.top_n)
    return RecommendationResponse(member_id=req.member_id, recommendations=recommendations)


# ------------------------------------------------------------------
# Batch scoring endpoint
# ------------------------------------------------------------------
@app.post("/predict/batch-claims", tags=["Models"])
def batch_claim_scoring(members: List[MemberProfile]):
    """Score up to 100 members in a single batch request."""
    if len(members) > 100:
        raise HTTPException(status_code=400, detail="Batch limit is 100 records.")

    results = [predict_claim_approval(m) for m in members]
    return {"count": len(results), "results": [r.dict() for r in results]}


# ------------------------------------------------------------------
# Run with: uvicorn src.api.main:app --reload --port 8000
# ------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)
