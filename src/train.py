"""Phase 2: baselines, model fitting, hyper-parameter search, threshold tuning, export.

Run:  python -m src.train
Outputs (artifacts/):
    churn_model.joblib        full sklearn Pipeline (feature eng + preprocessing + LightGBM)
    fallback_logreg.joblib    class-weighted logistic regression (serving fallback #1)
    model_metadata.json       threshold, versions, metrics, training ranges, vocabularies
    reference_profile.json    training distributions for drift monitoring
"""
from __future__ import annotations

import datetime as dt
import logging
import platform

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline

from src import config as C
from src.baselines import HEURISTIC_THRESHOLD, heuristic_score
from src.data_pipeline import build_preprocessor, clean, load_raw, split, xy
from src.drift_monitor import build_reference_profile
from src.evaluate import (bootstrap_pr_auc_ci, compute_metrics, plot_confusion, plot_feature_importance,
                          plot_pr_curves, save_json, select_threshold)

log = logging.getLogger("train")

PARAM_SPACE = {
    "n_estimators": [150, 300, 500, 800],
    "learning_rate": [0.01, 0.02, 0.03, 0.05],
    "num_leaves": [7, 15, 31],
    "min_child_samples": [20, 40, 80],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [0.0, 1.0, 5.0],
}
N_SEARCH = 30


def lgbm_pipeline(params, class_weight):
    return Pipeline([
        ("prep", build_preprocessor(scale_numeric=False)),   # trees don't need scaling
        ("model", LGBMClassifier(**params, class_weight=class_weight, subsample_freq=1,
                                 random_state=C.RANDOM_STATE, n_jobs=1, verbose=-1)),
    ])


def tune_lgbm(Xtr, ytr, Xva, yva, class_weight):
    """Random search; selection criterion = validation PR-AUC."""
    from sklearn.metrics import average_precision_score
    best, best_ap = None, -1
    for params in ParameterSampler(PARAM_SPACE, N_SEARCH, random_state=C.RANDOM_STATE):
        pipe = lgbm_pipeline(params, class_weight).fit(Xtr, ytr)
        ap = average_precision_score(yva, pipe.predict_proba(Xva)[:, 1])
        if ap > best_ap:
            best, best_ap = (params, pipe), ap
    log.info("best LGBM (class_weight=%s) val PR-AUC=%.4f params=%s", class_weight, best_ap, best[0])
    return best


def training_ranges(X: pd.DataFrame) -> dict:
    out = {}
    for c in C.NUMERIC_FEATURES:
        x = pd.to_numeric(X[c], errors="coerce").dropna()
        out[c] = {"min": float(x.min()), "max": float(x.max()),
                  "p01": float(x.quantile(.01)), "p99": float(x.quantile(.99)),
                  "median": float(x.median())}
    return out


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    C.ARTIFACT_DIR.mkdir(exist_ok=True); C.FIG_DIR.mkdir(parents=True, exist_ok=True)

    train, val, test = split(clean(load_raw()))
    (Xtr, ytr), (Xva, yva), (Xte, yte) = xy(train), xy(val), xy(test)
    log.info("train=%d val=%d test=%d prior=%.4f", len(ytr), len(yva), len(yte), ytr.mean())

    candidates = {}   # name -> (fitted object or None, val_scores, test_scores)

    # 1) Dummy prior baseline
    dummy = DummyClassifier(strategy="prior").fit(Xtr, ytr)
    candidates["Dummy (prior)"] = (dummy, dummy.predict_proba(Xva)[:, 1], dummy.predict_proba(Xte)[:, 1])

    # 2) Heuristic rule baseline (fixed threshold, not tuned)
    candidates["Heuristic rule"] = (None, heuristic_score(Xva), heuristic_score(Xte))

    # 3) Class-weighted logistic regression (interpretable baseline + fallback)
    logreg = Pipeline([("prep", build_preprocessor(scale_numeric=True)),
                       ("model", LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000))])
    logreg.fit(Xtr, ytr)
    candidates["LogReg (balanced)"] = (logreg, logreg.predict_proba(Xva)[:, 1], logreg.predict_proba(Xte)[:, 1])

    # 4) LightGBM without and with class weighting (ablation for imbalance handling)
    plain_params, lgb_plain = tune_lgbm(Xtr, ytr, Xva, yva, class_weight=None)
    candidates["LightGBM (unweighted)"] = (lgb_plain, lgb_plain.predict_proba(Xva)[:, 1], lgb_plain.predict_proba(Xte)[:, 1])
    w_params, lgb_w = tune_lgbm(Xtr, ytr, Xva, yva, class_weight="balanced")
    candidates["LightGBM (balanced)"] = (lgb_w, lgb_w.predict_proba(Xva)[:, 1], lgb_w.predict_proba(Xte)[:, 1])

    # Threshold per model chosen on VALIDATION only, then applied once on TEST
    results = {}
    for name, (_, s_va, s_te) in candidates.items():
        thr = HEURISTIC_THRESHOLD if name == "Heuristic rule" else (
            0.5 if name.startswith("Dummy") else select_threshold(yva, s_va))
        results[name] = {"val": compute_metrics(yva, s_va, thr), "test": compute_metrics(yte, s_te, thr)}
        results[name]["test"]["pr_auc_ci95"] = bootstrap_pr_auc_ci(yte, s_te)
        t = results[name]["test"]
        log.info("%-22s thr=%.3f | TEST PR-AUC=%.4f R@P50=%.4f F1m=%.4f P=%.3f R=%.3f",
                 name, thr, t["pr_auc"], t["recall_at_p50"], t["f1_macro"], t["precision"], t["recall"])

    # Production model: highest VALIDATION PR-AUC among ML candidates. Test set is
    # never used for selection. Class imbalance is handled in every candidate by
    # validation-tuned threshold moving; the ablation shows whether class-weighted
    # loss adds anything on top of it.
    prod_name = max(["LogReg (balanced)", "LightGBM (unweighted)", "LightGBM (balanced)"],
                    key=lambda n: results[n]["val"]["pr_auc"])
    prod_model = candidates[prod_name][0]
    best_params = {"LightGBM (unweighted)": plain_params, "LightGBM (balanced)": w_params}.get(
        prod_name, {"C": 1.0, "class_weight": "balanced"})
    threshold = results[prod_name]["val"]["threshold"]
    log.info("Selected production model: %s (threshold=%.4f)", prod_name, threshold)
    fb_threshold = results["LogReg (balanced)"]["val"]["threshold"]

    # ---- Serialization ----
    joblib.dump(prod_model, C.ARTIFACT_DIR / "churn_model.joblib", compress=3)
    joblib.dump(logreg, C.ARTIFACT_DIR / "fallback_logreg.joblib", compress=3)
    cat_vocab = {c: sorted(Xtr[c].dropna().astype(str).unique().tolist()) for c in C.CATEGORICAL_FEATURES}
    meta = {
        "model_name": prod_name, "model_version": C.MODEL_VERSION,
        "trained_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "decision_threshold": threshold, "fallback_threshold": fb_threshold,
        "heuristic_threshold": HEURISTIC_THRESHOLD,
        "threshold_policy": f"max recall s.t. precision >= {C.MIN_PRECISION} on validation",
        "train_prior": float(ytr.mean()), "best_params": best_params,
        "raw_features": C.RAW_FEATURES, "categorical_vocab": cat_vocab,
        "numeric_training_ranges": training_ranges(Xtr),
        "split_sizes": {"train": len(ytr), "val": len(yva), "test": len(yte)},
        "metrics": results,
        "env": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                "lightgbm": lightgbm.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    save_json(meta, C.ARTIFACT_DIR / "model_metadata.json")
    profile = build_reference_profile(Xtr, prod_model.predict_proba(Xtr)[:, 1])
    save_json(profile, C.ARTIFACT_DIR / "reference_profile.json")
    save_json(results, C.REPORT_DIR / "metrics.json")

    # ---- Figures ----
    plot_pr_curves(yte, {n: candidates[n][2] for n in
                         ["Heuristic rule", "LogReg (balanced)", "LightGBM (unweighted)", "LightGBM (balanced)"]},
                   C.FIG_DIR / "pr_curves.png")
    plot_confusion(yte, candidates[prod_name][2], threshold, C.FIG_DIR / "confusion_lgbm.png",
                   f"{prod_name} @ thr={threshold:.3f} (test)")
    names = prod_model.named_steps["prep"].named_steps["columns"].get_feature_names_out()
    imp = prod_model.named_steps["model"].booster_.feature_importance("gain")
    plot_feature_importance(names, imp, C.FIG_DIR / "feature_importance.png")
    log.info("Artifacts written to %s", C.ARTIFACT_DIR)


if __name__ == "__main__":
    main()
