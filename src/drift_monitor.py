"""Phase 4: feature / prediction drift monitoring (PSI + Kolmogorov-Smirnov).

Usage:
    python -m src.drift_monitor --current data/processed/test.csv
    python -m src.drift_monitor --simulate       # demo with a synthetically shifted batch

Alert policy (industry-standard PSI bands):
    PSI < 0.10        stable
    0.10 <= PSI < 0.25 WARN   -> investigate, watch next window
    PSI >= 0.25       ALERT  -> page on-call + trigger retraining job
KS test on numeric features: p < 0.01 with KS statistic >= 0.10 -> WARN.
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src import config as C

log = logging.getLogger(__name__)
EPS = 1e-4
PSI_WARN, PSI_ALERT = 0.10, 0.25
KS_PVALUE, KS_STAT = 0.01, 0.10
DRIFT_NUMERIC = C.NUMERIC_FEATURES
DRIFT_CATEGORICAL = C.CATEGORICAL_FEATURES + C.BINARY_INT_FEATURES
SCORE_BINS = np.linspace(0, 1, 11).tolist()


# --------------------------------------------------------------------------- #
# Reference profile (built from TRAIN at training time, stored as an artifact)
# --------------------------------------------------------------------------- #
def build_reference_profile(train_X: pd.DataFrame, train_scores: np.ndarray, n_bins=10) -> dict:
    prof = {"numeric": {}, "categorical": {}, "score": {}, "n_rows": int(len(train_X))}
    for col in DRIFT_NUMERIC:
        x = pd.to_numeric(train_X[col], errors="coerce").dropna().to_numpy()
        edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        counts, _ = np.histogram(x, bins=edges)
        prof["numeric"][col] = {
            "edges": [float(e) if np.isfinite(e) else (None if e < 0 else "inf") for e in edges],
            "props": (counts / counts.sum()).tolist(),
            "sample": np.random.default_rng(C.RANDOM_STATE).choice(x, min(len(x), 2000), replace=False).tolist(),
        }
    for col in DRIFT_CATEGORICAL:
        prof["categorical"][col] = train_X[col].astype(str).value_counts(normalize=True).to_dict()
    counts, _ = np.histogram(train_scores, bins=SCORE_BINS)
    prof["score"] = {"edges": SCORE_BINS, "props": (counts / counts.sum()).tolist()}
    return prof


def _edges(raw):
    return np.array([-np.inf if e is None else np.inf if e == "inf" else e for e in raw], float)


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(np.asarray(expected, float), EPS, None)
    a = np.clip(np.asarray(actual, float), EPS, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def status(p):
    return "ALERT" if p >= PSI_ALERT else "WARN" if p >= PSI_WARN else "OK"


def drift_report(profile: dict, cur_X: pd.DataFrame, cur_scores: np.ndarray | None = None) -> dict:
    rows = []
    for col, ref in profile["numeric"].items():
        x = pd.to_numeric(cur_X[col], errors="coerce").dropna().to_numpy()
        counts, _ = np.histogram(x, bins=_edges(ref["edges"]))
        p = psi(ref["props"], counts / max(counts.sum(), 1))
        ks = ks_2samp(ref["sample"], x)
        ks_flag = ks.pvalue < KS_PVALUE and ks.statistic >= KS_STAT
        st = status(p)
        if st == "OK" and ks_flag:
            st = "WARN"
        rows.append({"feature": col, "type": "numeric", "psi": round(p, 4),
                     "ks_stat": round(float(ks.statistic), 4),
                     "ks_pvalue": float(f"{ks.pvalue:.3g}"), "status": st})
    for col, ref in profile["categorical"].items():
        cur = cur_X[col].astype(str).value_counts(normalize=True).to_dict()
        cats = sorted(set(ref) | set(cur))
        p = psi([ref.get(c, 0) for c in cats], [cur.get(c, 0) for c in cats])
        unseen = sorted(set(cur) - set(ref))
        rows.append({"feature": col, "type": "categorical", "psi": round(p, 4),
                     "unseen_categories": unseen, "status": status(p)})
    out = {"features": rows}
    if cur_scores is not None:
        counts, _ = np.histogram(cur_scores, bins=profile["score"]["edges"])
        p = psi(profile["score"]["props"], counts / max(counts.sum(), 1))
        out["prediction_drift"] = {"psi": round(p, 4), "status": status(p),
                                   "mean_score": float(np.mean(cur_scores))}
    worst = max([r["status"] for r in rows] + [out.get("prediction_drift", {}).get("status", "OK")],
                key=["OK", "WARN", "ALERT"].index)
    out["overall_status"] = worst
    out["retrain_recommended"] = worst == "ALERT"
    return out


def simulate_drift(df: pd.DataFrame, seed=C.RANDOM_STATE) -> pd.DataFrame:
    """Synthetic 'next quarter' batch: +12 % price rise, 15 % of customers moved to
    month-to-month, 8 % using a new (unseen) payment method, younger tenure mix."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    d["MonthlyCharges"] = d["MonthlyCharges"] * 1.12 + rng.normal(0, 2, len(d))
    flip = rng.random(len(d)) < 0.15
    d.loc[flip, "Contract"] = "Month-to-month"
    new_pay = rng.random(len(d)) < 0.08
    d.loc[new_pay, "PaymentMethod"] = "Digital wallet"          # never seen in training
    d["tenure"] = (d["tenure"] * 0.85).round().astype(int)       # younger customer base
    d["TotalCharges"] = d["tenure"] * d["MonthlyCharges"]
    return d


def main():
    import joblib
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Feature & prediction drift report (PSI/KS)")
    ap.add_argument("--current", default=str(C.PROCESSED_DIR / "test.csv"))
    ap.add_argument("--simulate", action="store_true", help="apply synthetic drift to --current")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    profile = json.loads((C.ARTIFACT_DIR / "reference_profile.json").read_text())
    model = joblib.load(C.ARTIFACT_DIR / "churn_model.joblib")
    cur = pd.read_csv(a.current)
    if a.simulate:
        cur = simulate_drift(cur)
    scores = model.predict_proba(cur[C.RAW_FEATURES])[:, 1]
    rep = drift_report(profile, cur, scores)
    out = a.out or C.REPORT_DIR / ("drift_simulated.json" if a.simulate else "drift_test.json")
    json.dump(rep, open(out, "w"), indent=2)
    for r in rep["features"]:
        if r["status"] != "OK":
            log.warning("%-16s PSI=%.3f %s", r["feature"], r["psi"], r["status"])
    log.info("prediction PSI=%.3f | overall=%s | retrain=%s -> %s",
             rep["prediction_drift"]["psi"], rep["overall_status"], rep["retrain_recommended"], out)


if __name__ == "__main__":
    main()
