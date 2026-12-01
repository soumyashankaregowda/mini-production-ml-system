"""Central configuration: paths, feature space, constants.

Keeping every feature list and path in one place guarantees that training,
batch scoring and the online API all see the exact same feature contract.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "Telco-Customer-Churn.csv"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

RANDOM_STATE = 42
TEST_SIZE = 0.20   # held-out test partition (touched once, at the end)
VAL_SIZE = 0.20    # validation partition (model + threshold selection)

ID_COL = "customerID"
TARGET_COL = "Churn"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_INT_FEATURES = ["SeniorCitizen"]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
RAW_FEATURES = NUMERIC_FEATURES + BINARY_INT_FEATURES + CATEGORICAL_FEATURES

# Stateless engineered features (computed identically at train and serve time)
ENGINEERED_NUMERIC = ["avg_monthly_spend", "num_addon_services", "charge_gap"]
ADDON_SERVICES = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]

# Business assumption used for threshold selection: a retention offer is only
# worth sending if at least this share of contacted customers are real churners.
MIN_PRECISION = 0.50

MODEL_VERSION = "1.0.0"
