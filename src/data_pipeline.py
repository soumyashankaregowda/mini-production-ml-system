"""Phase 1: ingestion, cleaning and leak-free splitting.

Leakage safeguards
------------------
* The raw data is split BEFORE any statistic is computed.
* All stateful transforms (imputer medians, scaler mean/std, one-hot vocabularies)
  live inside an sklearn Pipeline that is fitted only on the training partition
  (see `build_preprocessor`) and merely applied to validation / test / inference.
* Feature engineering in `add_engineered_features` is row-wise and stateless,
  so it cannot leak information across rows or partitions.
"""
from __future__ import annotations

import logging
import urllib.request

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config as C

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Ingestion
# --------------------------------------------------------------------------- #
def fetch_raw(force: bool = False) -> None:
    """Download the public IBM Telco churn dataset if it is not present."""
    if C.RAW_CSV.exists() and not force:
        return
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    log.info("Downloading dataset from %s", C.DATA_URL)
    urllib.request.urlretrieve(C.DATA_URL, C.RAW_CSV)


def load_raw() -> pd.DataFrame:
    fetch_raw()
    return pd.read_csv(C.RAW_CSV)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Type coercion only - no statistics are computed here (no leakage)."""
    df = df.copy()
    # TotalCharges contains blank strings for brand-new customers (tenure == 0).
    # Coerce to NaN; the imputer (fitted on train only) fills it later.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    for col in C.CATEGORICAL_FEATURES:
        df[col] = df[col].astype("object").where(df[col].notna(), np.nan)
    df[C.TARGET_COL] = (df[C.TARGET_COL].astype(str).str.strip() == "Yes").astype(int)
    df = df.drop_duplicates(subset=C.ID_COL)
    return df


# --------------------------------------------------------------------------- #
# Leak-free split
# --------------------------------------------------------------------------- #
def split(df: pd.DataFrame):
    """Stratified 60 / 20 / 20 split.

    The Telco dataset is a cross-sectional snapshot (one row per customer, no
    event timestamp), so a stratified split is the correct choice: it keeps the
    ~26.5 % churn prior identical in every partition. If event timestamps were
    available we would cut by time instead (train < t1 <= val < t2 <= test).
    """
    train_val, test = train_test_split(
        df, test_size=C.TEST_SIZE, stratify=df[C.TARGET_COL],
        random_state=C.RANDOM_STATE,
    )
    val_rel = C.VAL_SIZE / (1.0 - C.TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_rel, stratify=train_val[C.TARGET_COL],
        random_state=C.RANDOM_STATE,
    )
    # Sanity: no customer appears in two partitions
    ids = [set(p[C.ID_COL]) for p in (train, val, test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "ID overlap!"
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def xy(df: pd.DataFrame):
    return df[C.RAW_FEATURES].copy(), df[C.TARGET_COL].to_numpy()


# --------------------------------------------------------------------------- #
# Preprocessing (fitted on TRAIN only, inside the model pipeline)
# --------------------------------------------------------------------------- #
def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """Stateless, row-wise feature engineering (identical at train/serve time)."""
    X = X.copy()
    tenure = pd.to_numeric(X["tenure"], errors="coerce")
    monthly = pd.to_numeric(X["MonthlyCharges"], errors="coerce")
    total = pd.to_numeric(X["TotalCharges"], errors="coerce")
    X["avg_monthly_spend"] = total / tenure.where(tenure > 0)   # NaN for tenure 0
    X["num_addon_services"] = sum(
        (X[c].astype(str) == "Yes").astype(int) for c in C.ADDON_SERVICES
    )
    # Positive gap => current bill is above historical average (price increase)
    X["charge_gap"] = monthly - X["avg_monthly_spend"]
    return X


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    numeric_cols = C.NUMERIC_FEATURES + C.ENGINEERED_NUMERIC + C.BINARY_INT_FEATURES
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        # handle_unknown='ignore' -> unseen categories become an all-zero vector
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    ct = ColumnTransformer(
        [("num", Pipeline(num_steps), numeric_cols),
         ("cat", cat_pipe, C.CATEGORICAL_FEATURES)],
        remainder="drop", verbose_feature_names_out=False,
    )
    return Pipeline([
        ("features", FunctionTransformer(add_engineered_features, validate=False)),
        ("columns", ct),
    ])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = clean(load_raw())
    train, val, test = split(df)
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_csv(C.PROCESSED_DIR / f"{name}.csv", index=False)
        log.info("%-5s rows=%5d churn_rate=%.4f", name, len(part), part[C.TARGET_COL].mean())
    # Unlabelled "unseen" file used to demo the batch CLI
    test.drop(columns=[C.TARGET_COL]).to_csv(C.PROCESSED_DIR / "unseen_customers.csv", index=False)


if __name__ == "__main__":
    main()
