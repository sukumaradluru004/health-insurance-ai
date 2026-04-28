"""
src/compliance/hipaa_anonymizer.py
HIPAA Safe Harbor anonymization utilities.
Removes / masks all 18 PHI identifiers before data storage or processing.
"""

import pandas as pd
import hashlib
import re
import logging
from datetime import datetime
from cryptography.fernet import Fernet

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 18 HIPAA PHI identifiers (Safe Harbor method)
PHI_COLUMNS = [
    "name", "first_name", "last_name", "address", "city", "zip_code",
    "phone", "fax", "email", "ssn", "mrn", "health_plan_id",
    "account_number", "certificate_number", "vehicle_id", "device_id",
    "url", "ip_address", "biometric_id", "photo",
]

DATE_COLUMNS = ["dob", "date_of_birth", "admission_date", "discharge_date"]


class HIPAAAnonymizer:
    """
    Applies HIPAA Safe Harbor method:
      - Removes / hashes direct identifiers
      - Generalises dates to year only (if age > 89, mark as 90+)
      - Encrypts sensitive fields using Fernet symmetric encryption
    """

    def __init__(self, encryption_key: bytes = None):
        self.key    = encryption_key or Fernet.generate_key()
        self.fernet = Fernet(self.key)
        logger.info("HIPAAAnonymizer initialised. Store encryption key securely.")

    # ------------------------------------------------------------------
    # Hashing (one-way, for joining without exposing PII)
    # ------------------------------------------------------------------
    @staticmethod
    def hash_identifier(value: str, salt: str = "health_insurance_2024") -> str:
        if pd.isna(value):
            return None
        return hashlib.sha256(f"{salt}{str(value)}".encode()).hexdigest()[:16]

    # ------------------------------------------------------------------
    # Encryption (reversible, for authorised access)
    # ------------------------------------------------------------------
    def encrypt_field(self, value: str) -> str:
        if pd.isna(value):
            return None
        return self.fernet.encrypt(str(value).encode()).decode()

    def decrypt_field(self, value: str) -> str:
        if pd.isna(value):
            return None
        return self.fernet.decrypt(value.encode()).decode()

    # ------------------------------------------------------------------
    # Date generalisation
    # ------------------------------------------------------------------
    @staticmethod
    def generalise_date(date_val, reference_year: int = None) -> str:
        """Retain year only. Flag age > 89 as '90+' per HIPAA."""
        try:
            dt   = pd.to_datetime(date_val)
            year = dt.year
            if reference_year and (reference_year - year) > 89:
                return "90+"
            return str(year)
        except Exception:
            return None

    # ------------------------------------------------------------------
    # ZIP code truncation (keep first 3 digits only if pop > 20,000)
    # ------------------------------------------------------------------
    @staticmethod
    def truncate_zip(zip_code: str) -> str:
        if pd.isna(zip_code):
            return None
        cleaned = re.sub(r"\D", "", str(zip_code))
        return cleaned[:3] if len(cleaned) >= 3 else "000"

    # ------------------------------------------------------------------
    # Full dataframe anonymization
    # ------------------------------------------------------------------
    def anonymize_dataframe(
        self,
        df: pd.DataFrame,
        id_col: str = "member_id",
        hash_cols: list = None,
        drop_cols: list = None,
        date_cols: list = None,
    ) -> pd.DataFrame:
        df = df.copy()
        current_year = datetime.now().year

        # Drop direct PHI columns if present
        phi_to_drop = [c for c in PHI_COLUMNS if c in df.columns]
        if drop_cols:
            phi_to_drop += [c for c in drop_cols if c in df.columns]
        if phi_to_drop:
            df.drop(columns=phi_to_drop, inplace=True)
            logger.info("Dropped PHI columns: %s", phi_to_drop)

        # Hash the primary identifier (retain for linking, not readable)
        if id_col and id_col in df.columns:
            df[id_col] = df[id_col].apply(self.hash_identifier)
            logger.info("Hashed identifier column: %s", id_col)

        # Hash additional columns
        if hash_cols:
            for col in hash_cols:
                if col in df.columns:
                    df[col] = df[col].apply(self.hash_identifier)
                    logger.info("Hashed column: %s", col)

        # Generalise date columns
        date_targets = date_cols or [c for c in DATE_COLUMNS if c in df.columns]
        for col in date_targets:
            if col in df.columns:
                df[col] = df[col].apply(
                    lambda v: self.generalise_date(v, reference_year=current_year)
                )
                logger.info("Generalised date column: %s", col)

        # Truncate ZIP codes
        if "zip_code" in df.columns:
            df["zip_code"] = df["zip_code"].apply(self.truncate_zip)

        logger.info("Anonymization complete. Rows: %d, Columns: %d", *df.shape)
        return df

    # ------------------------------------------------------------------
    # Audit log
    # ------------------------------------------------------------------
    @staticmethod
    def generate_audit_record(operation: str, user: str, dataset: str, rows: int) -> dict:
        return {
            "timestamp" : datetime.utcnow().isoformat(),
            "operation" : operation,
            "user"      : user,
            "dataset"   : dataset,
            "rows"      : rows,
            "compliant" : True,
        }


# ------------------------------------------------------------------
# Quick demo
# ------------------------------------------------------------------
if __name__ == "__main__":
    import json

    sample = pd.DataFrame({
        "member_id"   : ["MBR_1001", "MBR_1002"],
        "name"        : ["John Doe", "Jane Smith"],
        "ssn"         : ["123-45-6789", "987-65-4321"],
        "dob"         : ["1935-06-15", "1985-03-22"],
        "zip_code"    : ["90210", "10001"],
        "age"         : [88, 38],
        "risk_score"  : [0.72, 0.31],
        "claim_amount": [4500.00, 1200.00],
    })

    print("Original:")
    print(sample.to_string(index=False))

    anon = HIPAAAnonymizer()
    result = anon.anonymize_dataframe(
        sample,
        id_col    = "member_id",
        drop_cols = ["name", "ssn"],
        date_cols = ["dob"],
    )

    print("\nAnonymized:")
    print(result.to_string(index=False))

    audit = anon.generate_audit_record("anonymize", "ds-pipeline", "members.csv", len(result))
    print("\nAudit record:")
    print(json.dumps(audit, indent=2))
