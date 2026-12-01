"""Central configuration for paths, schemas, and ML parameters."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
WAREHOUSE_DIR = DATA_DIR / "warehouse"
PREDICTIONS_DIR = DATA_DIR / "predictions"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

RAW_CUSTOMERS_CSV = RAW_DIR / "customers_raw.csv"
WAREHOUSE_DB = WAREHOUSE_DIR / "churn_warehouse.db"
PREDICTIONS_CSV = PREDICTIONS_DIR / "churn_predictions.csv"

MODEL_PATH = MODELS_DIR / "churn_model.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"
QUALITY_REPORT_PATH = REPORTS_DIR / "data_quality_report.json"

RANDOM_SEED = 42
DEFAULT_NUM_CUSTOMERS = 2500
TEST_SIZE = 0.2

REQUIRED_RAW_COLUMNS = [
    "customer_id",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "contract_type",
    "payment_method",
    "internet_service",
    "support_tickets",
    "avg_weekly_usage_hours",
    "churned",
]

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_tickets",
    "avg_weekly_usage_hours",
    "avg_spend_per_month",
    "tickets_per_month",
    "is_new_customer",
    "high_value_flag",
]

CATEGORICAL_FEATURES = [
    "contract_type",
    "payment_method",
    "internet_service",
]

TARGET_COLUMN = "churned"


def ensure_directories() -> None:
    """Create all required output directories if they do not exist."""
    for directory in (RAW_DIR, WAREHOUSE_DIR, PREDICTIONS_DIR, MODELS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
