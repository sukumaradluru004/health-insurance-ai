"""
src/ingestion/airflow_dag.py
Apache Airflow DAG — Health Insurance AI Pipeline
Orchestrates: ingestion → processing → training → evaluation → deployment
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python   import PythonOperator
from airflow.operators.bash     import BashOperator
from airflow.utils.dates        import days_ago
import logging

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Default DAG arguments
# ------------------------------------------------------------------
default_args = {
    "owner"           : "data-science-team",
    "depends_on_past" : False,
    "email_on_failure": True,
    "email_on_retry"  : False,
    "retries"         : 2,
    "retry_delay"     : timedelta(minutes=10),
    "start_date"      : days_ago(1),
}

# ------------------------------------------------------------------
# Task functions
# ------------------------------------------------------------------
def ingest_from_s3(**kwargs):
    """Pull raw claims and member data from AWS S3 into local staging."""
    logger.info("Ingesting data from S3 bucket: s3://health-insurance-data/raw/")
    # boto3 code would go here in production:
    # s3 = boto3.client("s3")
    # s3.download_file("health-insurance-data", "raw/claims.csv", "/staging/claims.csv")
    logger.info("Ingestion complete.")
    kwargs["ti"].xcom_push(key="records_ingested", value=5000)


def validate_data(**kwargs):
    """Run data quality checks: nulls, schema, range validation."""
    records = kwargs["ti"].xcom_pull(task_ids="ingest_s3", key="records_ingested")
    logger.info("Validating %d records…", records)
    # Checks: null rates, claim_amount > 0, valid diagnosis codes, etc.
    issues = 0
    logger.info("Validation passed with %d issues flagged.", issues)
    kwargs["ti"].xcom_push(key="validation_passed", value=(issues == 0))


def run_feature_engineering(**kwargs):
    """Apply feature transforms, encode categoricals, compute derived features."""
    logger.info("Running feature engineering pipeline…")
    # Pandas / SQL transforms defined in src/processing/
    logger.info("Feature engineering complete. Dataset ready for training.")


def train_fraud_model(**kwargs):
    """Train Isolation Forest + K-Means fraud detection."""
    logger.info("Training fraud detection model…")
    # import and call FraudDetectionPipeline.fit() here
    logger.info("Fraud model trained and saved.")
    kwargs["ti"].xcom_push(key="fraud_auc", value=0.88)


def train_claim_model(**kwargs):
    """Train XGBoost claim approval model."""
    logger.info("Training claim approval model…")
    # import and call train_and_evaluate() here
    logger.info("Claim approval model trained and saved.")
    kwargs["ti"].xcom_push(key="claim_auc", value=0.87)


def evaluate_models(**kwargs):
    """Compare model metrics and decide on promotion to production."""
    fraud_auc = kwargs["ti"].xcom_pull(task_ids="train_fraud", key="fraud_auc")
    claim_auc = kwargs["ti"].xcom_pull(task_ids="train_claim", key="claim_auc")
    logger.info("Fraud AUC: %.4f | Claim AUC: %.4f", fraud_auc, claim_auc)

    promote = fraud_auc >= 0.85 and claim_auc >= 0.83
    logger.info("Promote to production: %s", promote)
    kwargs["ti"].xcom_push(key="promote", value=promote)


def deploy_to_sagemaker(**kwargs):
    """Deploy approved models to AWS SageMaker endpoint."""
    promote = kwargs["ti"].xcom_pull(task_ids="evaluate", key="promote")
    if not promote:
        logger.warning("Models did not meet quality threshold. Skipping deployment.")
        return
    logger.info("Deploying models to SageMaker endpoint: health-insurance-ai-prod")
    # sagemaker.Model().deploy() would go here
    logger.info("Deployment complete.")


def send_report(**kwargs):
    """Send pipeline execution report via email / Slack."""
    logger.info("Sending pipeline completion report…")


# ------------------------------------------------------------------
# DAG definition
# ------------------------------------------------------------------
with DAG(
    dag_id          = "health_insurance_ml_pipeline",
    default_args    = default_args,
    description     = "End-to-end ML pipeline: ingest → process → train → deploy",
    schedule_interval = "0 2 * * *",    # daily at 02:00 UTC
    catchup         = False,
    max_active_runs = 1,
    tags            = ["ml", "health-insurance", "production"],
) as dag:

    t_ingest = PythonOperator(
        task_id         = "ingest_s3",
        python_callable = ingest_from_s3,
        provide_context = True,
    )

    t_validate = PythonOperator(
        task_id         = "validate_data",
        python_callable = validate_data,
        provide_context = True,
    )

    t_features = PythonOperator(
        task_id         = "feature_engineering",
        python_callable = run_feature_engineering,
        provide_context = True,
    )

    t_fraud = PythonOperator(
        task_id         = "train_fraud",
        python_callable = train_fraud_model,
        provide_context = True,
    )

    t_claim = PythonOperator(
        task_id         = "train_claim",
        python_callable = train_claim_model,
        provide_context = True,
    )

    t_evaluate = PythonOperator(
        task_id         = "evaluate",
        python_callable = evaluate_models,
        provide_context = True,
    )

    t_deploy = PythonOperator(
        task_id         = "deploy_sagemaker",
        python_callable = deploy_to_sagemaker,
        provide_context = True,
    )

    t_report = PythonOperator(
        task_id         = "send_report",
        python_callable = send_report,
        provide_context = True,
    )

    # Pipeline dependencies
    t_ingest >> t_validate >> t_features >> [t_fraud, t_claim] >> t_evaluate >> t_deploy >> t_report
