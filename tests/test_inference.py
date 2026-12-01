import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.data_pipeline import clean, load_raw, split, xy
from src.serving.inference import ChurnPredictor
from src.serving.schemas import CustomerFeatures

VALID = CustomerFeatures.model_config["json_schema_extra"]["example"]


@pytest.fixture(scope="module")
def predictor():
    return ChurnPredictor()


@pytest.fixture(scope="module")
def parts():
    return split(clean(load_raw()))


def test_split_is_disjoint_and_stratified(parts):
    tr, va, te = parts
    assert not set(tr[C.ID_COL]) & set(te[C.ID_COL])
    assert not set(va[C.ID_COL]) & set(te[C.ID_COL])
    for p in (va, te):
        assert abs(p[C.TARGET_COL].mean() - tr[C.TARGET_COL].mean()) < 0.01


def test_preprocessor_fitted_on_train_only(predictor, parts):
    """Leakage guard: imputer medians must equal TRAIN medians, not full-data medians."""
    tr, _, _ = parts
    prep = predictor.primary.named_steps["prep"]
    imputer = prep.named_steps["columns"].named_transformers_["num"].named_steps["impute"]
    feats = prep.named_steps["features"].transform(xy(tr)[0])
    expected = feats["TotalCharges"].median()
    idx = list(imputer.feature_names_in_).index("TotalCharges")
    assert imputer.statistics_[idx] == pytest.approx(expected)


def test_probabilities_valid_and_deterministic(predictor, parts):
    _, _, te = parts
    X = te[C.RAW_FEATURES]
    p1 = predictor.predict_frame(X)["churn_probability"].to_numpy()
    p2 = predictor.predict_frame(X)["churn_probability"].to_numpy()
    assert np.all((p1 >= 0) & (p1 <= 1)) and np.array_equal(p1, p2)


def test_serving_matches_offline_model(predictor, parts):
    """Train/serve skew guard: record path == DataFrame path."""
    _, _, te = parts
    rows = te.head(50)
    offline = predictor.primary.predict_proba(rows[C.RAW_FEATURES])[:, 1]
    online = [r["churn_probability"] for r in predictor.predict_records(
        rows[C.RAW_FEATURES + [C.ID_COL]].to_dict("records"))]
    assert np.allclose(offline, online, atol=1e-6)


def test_unseen_category_and_missing_are_scored(predictor):
    rec = {**VALID, "PaymentMethod": "Crypto", "TotalCharges": None, "gender": None}
    out = predictor.predict_records([rec])[0]
    assert 0 <= out["churn_probability"] <= 1 and out["model_used"] == "primary"
    joined = " ".join(out["warnings"])
    assert "unseen_category:PaymentMethod" in joined and "missing:TotalCharges" in joined


def test_fallback_chain(predictor):
    class Broken:
        def predict_proba(self, X):
            raise RuntimeError("boom")
    saved = predictor.primary, predictor.fallback
    try:
        predictor.primary = Broken()
        assert predictor.predict_records([VALID])[0]["model_used"] == "fallback_logreg"
        predictor.fallback = Broken()
        assert predictor.predict_records([VALID])[0]["model_used"] == "heuristic"
    finally:
        predictor.primary, predictor.fallback = saved


def test_fastpath_parity(predictor, parts):
    """Optimised single-record path must match the sklearn pipeline exactly."""
    _, _, te = parts
    recs = te[C.RAW_FEATURES].replace({np.nan: None}).to_dict("records")
    recs += [{**VALID, "PaymentMethod": "Crypto", "TotalCharges": None, "gender": None},
             {**VALID, "tenure": 0, "TotalCharges": None}, {**VALID, "MonthlyCharges": 5000.0},
             {"tenure": 3, "MonthlyCharges": 50.0, "Contract": "Two year"}]
    fast = np.array([predictor.fast.predict_one(r) for r in recs])
    full = predictor.primary.predict_proba(predictor.to_frame(recs)[C.RAW_FEATURES])[:, 1]
    assert np.allclose(fast, full, atol=1e-9)


def test_fast_and_vectorised_warnings_agree(predictor):
    recs = [{**VALID, "PaymentMethod": "Crypto", "TotalCharges": None}, {**VALID, "MonthlyCharges": 5000.0}]
    vec = predictor.input_warnings(predictor.to_frame(recs))
    rec = [predictor.record_warnings(r) for r in recs]
    assert [sorted(a) for a in vec] == [sorted(b) for b in rec]
