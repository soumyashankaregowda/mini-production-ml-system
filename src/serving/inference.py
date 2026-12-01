"""Shared inference core used by BOTH the FastAPI service and the batch CLI.

Graceful degradation chain:
    1. primary   - LightGBM pipeline (churn_model.joblib)
    2. fallback  - class-weighted logistic regression (fallback_logreg.joblib)
    3. heuristic - rule-based score from raw fields (cannot fail on valid schema)
Every prediction is tagged with `model_used` so degradation is observable.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config as C
from src.baselines import heuristic_score

log = logging.getLogger("inference")


class FastPath:
    """Single-record scoring path compiled from the FITTED sklearn pipeline.

    Profiling showed the LightGBM call costs ~0.3 ms while DataFrame construction
    and ColumnTransformer overhead cost ~10 ms per single request. This class
    reads the fitted imputer statistics / one-hot vocabularies out of the pipeline
    (no refitting, no new statistics) and builds the feature vector in plain
    Python, then calls the LightGBM booster directly. Numerical parity with the
    full pipeline is enforced by tests/test_inference.py::test_fastpath_parity.
    """

    def __init__(self, pipeline):
        ct = pipeline.named_steps["prep"].named_steps["columns"]
        num_pipe, cat_pipe = ct.named_transformers_["num"], ct.named_transformers_["cat"]
        self.num_cols = list(ct.transformers_[0][2])
        self.cat_cols = list(ct.transformers_[1][2])
        self.num_fill = num_pipe.named_steps["impute"].statistics_.astype(float)
        scaler = num_pipe.named_steps.get("scale")
        self.mean = scaler.mean_ if scaler is not None else np.zeros(len(self.num_cols))
        self.scale = scaler.scale_ if scaler is not None else np.ones(len(self.num_cols))
        self.cat_fill = cat_pipe.named_steps["impute"].statistics_
        self.cat_index = [{v: i for i, v in enumerate(cats)}
                          for cats in cat_pipe.named_steps["onehot"].categories_]
        self.cat_offsets = np.cumsum([0] + [len(c) for c in self.cat_index])
        self.n_features = len(self.num_cols) + int(self.cat_offsets[-1])
        self.booster = pipeline.named_steps["model"].booster_
        self.source = pipeline   # fast path is valid only for this exact pipeline

    @staticmethod
    def _num(v):
        try:
            f = float(v)
            return f if np.isfinite(f) else np.nan
        except (TypeError, ValueError):
            return np.nan

    def vector(self, rec: dict) -> np.ndarray:
        tenure, monthly, total = (self._num(rec.get(k)) for k in ("tenure", "MonthlyCharges", "TotalCharges"))
        avg = total / tenure if tenure > 0 else np.nan
        derived = {"avg_monthly_spend": avg,
                   "num_addon_services": float(sum(str(rec.get(c)) == "Yes" for c in C.ADDON_SERVICES)),
                   "charge_gap": monthly - avg}
        x = np.zeros(self.n_features)
        for j, col in enumerate(self.num_cols):
            v = derived[col] if col in derived else self._num(rec.get(col))
            x[j] = ((self.num_fill[j] if np.isnan(v) else v) - self.mean[j]) / self.scale[j]
        base = len(self.num_cols)
        for k, col in enumerate(self.cat_cols):
            v = rec.get(col)
            v = self.cat_fill[k] if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
            idx = self.cat_index[k].get(v)
            if idx is not None:                       # unseen category -> all zeros
                x[base + self.cat_offsets[k] + idx] = 1.0
        return x

    def predict_one(self, rec: dict) -> float:
        return float(self.booster.predict(self.vector(rec).reshape(1, -1))[0])


class ChurnPredictor:
    FAST_PATH_MAX_ROWS = 16   # below this, per-record fast path beats vectorised pandas

    def __init__(self, artifact_dir: Path = C.ARTIFACT_DIR):
        self.meta = json.loads((artifact_dir / "model_metadata.json").read_text())
        self.version = self.meta["model_version"]
        self.threshold = float(self.meta["decision_threshold"])
        self.fb_threshold = float(self.meta["fallback_threshold"])
        self.h_threshold = float(self.meta["heuristic_threshold"])
        self.vocab = {k: set(v) for k, v in self.meta["categorical_vocab"].items()}
        self.ranges = self.meta["numeric_training_ranges"]
        self.primary = self._load(artifact_dir / "churn_model.joblib")
        self.fallback = self._load(artifact_dir / "fallback_logreg.joblib")
        self.fast = None
        if self.primary is not None:
            try:
                self.fast = FastPath(self.primary)
            except Exception as e:   # noqa: BLE001 - fast path is an optimisation only
                log.warning("fast path unavailable, using pipeline path: %s", e)

    @staticmethod
    def _load(path):
        try:
            return joblib.load(path)
        except Exception as e:   # noqa: BLE001 - service must start in degraded mode
            log.error("failed to load %s: %s", path.name, e)
            return None

    # ------------------------------------------------------------------ #
    def to_frame(self, records: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame.from_records(records)
        for c in C.RAW_FEATURES + [C.ID_COL]:
            if c not in df:
                df[c] = np.nan
        for c in C.NUMERIC_FEATURES + C.BINARY_INT_FEATURES:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        for c in C.CATEGORICAL_FEATURES:
            df[c] = df[c].astype("object").where(df[c].notna(), np.nan)
        return df

    def input_warnings(self, X: pd.DataFrame) -> list[list[str]]:
        """Vectorised data-quality flags per row (missing / unseen / out-of-range)."""
        flags = [[] for _ in range(len(X))]
        for c in C.RAW_FEATURES:
            for i in np.flatnonzero(X[c].isna().to_numpy()):
                flags[i].append(f"missing:{c}(imputed)")
        for c in C.CATEGORICAL_FEATURES:
            s = X[c]
            mask = s.notna() & ~s.astype(str).isin(self.vocab[c])
            for i in np.flatnonzero(mask.to_numpy()):
                flags[i].append(f"unseen_category:{c}={s.iloc[i]}")
        for c, r in self.ranges.items():
            v = X[c]
            mask = v.notna() & ((v < r["min"]) | (v > r["max"]))
            for i in np.flatnonzero(mask.to_numpy()):
                flags[i].append(f"out_of_training_range:{c}={v.iloc[i]:g}")
        return flags

    def predict_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        """Vectorised scoring with the degradation chain."""
        feats = X[C.RAW_FEATURES]
        for name, model, thr in (("primary", self.primary, self.threshold),
                                 ("fallback_logreg", self.fallback, self.fb_threshold)):
            if model is None:
                continue
            try:
                p = model.predict_proba(feats)[:, 1]
                if not np.all(np.isfinite(p)):
                    raise ValueError("non-finite probabilities")
                return pd.DataFrame({"churn_probability": p, "churn_prediction": p >= thr,
                                     "decision_threshold": thr, "model_used": name}, index=X.index)
            except Exception as e:   # noqa: BLE001
                log.exception("%s model failed, degrading: %s", name, e)
        p = heuristic_score(feats)
        return pd.DataFrame({"churn_probability": p, "churn_prediction": p >= self.h_threshold,
                             "decision_threshold": self.h_threshold, "model_used": "heuristic"},
                            index=X.index)

    def record_warnings(self, rec: dict) -> list[str]:
        """Per-record equivalent of `input_warnings` (no pandas)."""
        w = []
        for c in C.RAW_FEATURES:
            v = rec.get(c)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                w.append(f"missing:{c}(imputed)")
        for c in C.CATEGORICAL_FEATURES:
            v = rec.get(c)
            if v is not None and str(v) not in self.vocab[c]:
                w.append(f"unseen_category:{c}={v}")
        for c, r in self.ranges.items():
            v = rec.get(c)
            if v is not None and (v < r["min"] or v > r["max"]):
                w.append(f"out_of_training_range:{c}={v:g}")
        return w

    def _fast_records(self, records: list[dict]) -> list[dict]:
        out = []
        for rec in records:
            p = self.fast.predict_one(rec)
            if not np.isfinite(p):
                raise ValueError("non-finite probability")
            cid = rec.get(C.ID_COL)
            out.append({"customerID": None if cid is None else str(cid),
                        "churn_probability": round(p, 6), "churn_prediction": p >= self.threshold,
                        "decision_threshold": self.threshold, "model_used": "primary",
                        "model_version": self.version, "warnings": self.record_warnings(rec)})
        return out

    def predict_records(self, records: list[dict]) -> list[dict]:
        if self.fast is not None and self.fast.source is self.primary and len(records) <= self.FAST_PATH_MAX_ROWS:
            try:
                return self._fast_records(records)
            except Exception as e:   # noqa: BLE001 - fall through to full chain
                log.warning("fast path failed (%s); using pipeline path", e)
        X = self.to_frame(records)
        out = self.predict_frame(X)
        warns = self.input_warnings(X)
        res = []
        for i, (_, row) in enumerate(out.iterrows()):
            cid = X[C.ID_COL].iloc[i]
            res.append({
                "customerID": None if pd.isna(cid) else str(cid),
                "churn_probability": round(float(row.churn_probability), 6),
                "churn_prediction": bool(row.churn_prediction),
                "decision_threshold": float(row.decision_threshold),
                "model_used": row.model_used,
                "model_version": self.version,
                "warnings": warns[i],
            })
        return res
