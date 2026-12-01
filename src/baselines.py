"""Interpretable heuristic baseline.

Also used as the last-resort fallback in serving when no ML model can score,
so it must depend only on raw fields and never raise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HEURISTIC_THRESHOLD = 0.5


def heuristic_score(X: pd.DataFrame) -> np.ndarray:
    """Domain rule-of-thumb risk score in [0, 1].

    Month-to-month contracts, short tenure, fibre internet and electronic-check
    payment are the classic churn risk factors in telecom.
    """
    def col(name, default=""):
        return X[name].astype(str) if name in X else pd.Series(default, index=X.index)

    tenure = pd.to_numeric(X.get("tenure", pd.Series(np.nan, index=X.index)), errors="coerce")
    score = (
        0.50 * (col("Contract") == "Month-to-month").astype(float)
        + 0.25 * (tenure.fillna(99) < 12).astype(float)
        + 0.15 * (col("InternetService") == "Fiber optic").astype(float)
        + 0.10 * (col("PaymentMethod") == "Electronic check").astype(float)
    )
    return score.clip(0, 1).to_numpy()
