"""
tests/test_core.py
Unit tests for fraud detection, claim approval, HIPAA compliance, and API.
"""

import pytest
import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models.fraud_detection  import FraudDetectionPipeline, FRAUD_FEATURES
from src.compliance.hipaa_anonymizer import HIPAAAnonymizer


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------
@pytest.fixture
def sample_claims():
    np.random.seed(0)
    return pd.DataFrame({
        "claim_amount"        : np.random.lognormal(7, 1, 200),
        "approved_amount"     : np.random.lognormal(6.8, 1, 200),
        "claim_frequency_30d" : np.random.randint(1, 15, 200),
        "is_fraud"            : np.random.choice([0, 1], 200, p=[0.93, 0.07]),
    })

@pytest.fixture
def sample_members():
    return pd.DataFrame({
        "age"               : [35, 55, 28, 72],
        "bmi"               : [24.0, 31.5, 22.0, 28.0],
        "smoker"            : [0, 1, 0, 0],
        "chronic_conditions": [0, 3, 0, 2],
        "prior_rejections"  : [0, 1, 0, 0],
        "member_since_years": [2.0, 8.5, 0.5, 12.0],
        "risk_score"        : [0.2, 0.75, 0.1, 0.55],
        "high_risk_flag"    : [0, 1, 0, 1],
    })

@pytest.fixture
def phi_dataframe():
    return pd.DataFrame({
        "member_id"   : ["MBR_001", "MBR_002"],
        "name"        : ["Alice Brown", "Bob Smith"],
        "ssn"         : ["111-22-3333", "444-55-6666"],
        "dob"         : ["1930-01-01", "1985-07-15"],
        "zip_code"    : ["90210", "10001"],
        "risk_score"  : [0.8, 0.3],
    })


# ------------------------------------------------------------------
# Fraud Detection Tests
# ------------------------------------------------------------------
class TestFraudDetectionPipeline:

    def test_fit_predict(self, sample_claims):
        pipeline = FraudDetectionPipeline(contamination=0.07)
        pipeline.fit(sample_claims)
        result = pipeline.predict(sample_claims)
        assert "fraud_flag" in result.columns
        assert "iso_score"  in result.columns
        assert result["fraud_flag"].isin([0, 1]).all()

    def test_fraud_rate_reasonable(self, sample_claims):
        pipeline = FraudDetectionPipeline(contamination=0.07)
        pipeline.fit(sample_claims)
        result   = pipeline.predict(sample_claims)
        rate     = result["fraud_flag"].mean()
        assert 0.02 <= rate <= 0.25, f"Fraud rate {rate:.2%} seems unreasonable"

    def test_predict_requires_fit(self, sample_claims):
        pipeline = FraudDetectionPipeline()
        with pytest.raises(RuntimeError, match="fit"):
            pipeline.predict(sample_claims)

    def test_missing_features_raises(self, sample_claims):
        pipeline = FraudDetectionPipeline()
        pipeline.fit(sample_claims)
        bad_df = sample_claims.drop(columns=["claim_amount"])
        with pytest.raises(ValueError, match="Missing columns"):
            pipeline.predict(bad_df)

    def test_evaluate_returns_auc(self, sample_claims):
        pipeline = FraudDetectionPipeline(contamination=0.07)
        pipeline.fit(sample_claims)
        result   = pipeline.predict(sample_claims)
        metrics  = pipeline.evaluate(result, y_true_col="is_fraud")
        assert "auc_roc" in metrics
        assert 0.0 <= metrics["auc_roc"] <= 1.0


# ------------------------------------------------------------------
# HIPAA Anonymizer Tests
# ------------------------------------------------------------------
class TestHIPAAAnonymizer:

    def test_phi_columns_removed(self, phi_dataframe):
        anon   = HIPAAAnonymizer()
        result = anon.anonymize_dataframe(phi_dataframe, drop_cols=["name", "ssn"])
        assert "name" not in result.columns
        assert "ssn"  not in result.columns

    def test_member_id_hashed(self, phi_dataframe):
        anon   = HIPAAAnonymizer()
        result = anon.anonymize_dataframe(phi_dataframe, id_col="member_id")
        assert result["member_id"].iloc[0] != "MBR_001"
        assert len(result["member_id"].iloc[0]) == 16    # SHA-256 truncated

    def test_dob_generalised_to_year(self, phi_dataframe):
        anon   = HIPAAAnonymizer()
        result = anon.anonymize_dataframe(phi_dataframe, date_cols=["dob"])
        dob_vals = result["dob"].tolist()
        assert "90+" in dob_vals    # 1930 → age 94 → "90+"
        assert "1985" in dob_vals

    def test_zip_truncated(self, phi_dataframe):
        anon   = HIPAAAnonymizer()
        result = anon.anonymize_dataframe(phi_dataframe)
        assert result["zip_code"].iloc[0] == "902"
        assert result["zip_code"].iloc[1] == "100"

    def test_non_phi_columns_preserved(self, phi_dataframe):
        anon   = HIPAAAnonymizer()
        result = anon.anonymize_dataframe(phi_dataframe)
        assert "risk_score" in result.columns
        assert result["risk_score"].iloc[0] == 0.8

    def test_hash_deterministic(self):
        assert HIPAAAnonymizer.hash_identifier("MBR_001") == HIPAAAnonymizer.hash_identifier("MBR_001")
        assert HIPAAAnonymizer.hash_identifier("MBR_001") != HIPAAAnonymizer.hash_identifier("MBR_002")

    def test_encrypt_decrypt_roundtrip(self):
        anon  = HIPAAAnonymizer()
        orig  = "sensitive_value_123"
        enc   = anon.encrypt_field(orig)
        dec   = anon.decrypt_field(enc)
        assert dec == orig
        assert enc != orig


# ------------------------------------------------------------------
# Data generation smoke test
# ------------------------------------------------------------------
class TestSyntheticDataGeneration:

    def test_claims_shape(self):
        from src.ingestion.generate_synthetic_data import generate_claims
        df = generate_claims(100)
        assert len(df) == 100
        assert "claim_id"   in df.columns
        assert "is_fraud"   in df.columns
        assert df["is_fraud"].isin([0, 1]).all()

    def test_members_shape(self):
        from src.ingestion.generate_synthetic_data import generate_members
        df = generate_members(50)
        assert len(df) == 50
        assert "risk_score"     in df.columns
        assert "high_risk_flag" in df.columns
        assert df["risk_score"].between(0, 1).all()

    def test_clinical_notes_shape(self):
        from src.ingestion.generate_synthetic_data import generate_clinical_notes
        df = generate_clinical_notes(20)
        assert len(df) == 20
        assert "clinical_note"   in df.columns
        assert "diagnosis_label" in df.columns
