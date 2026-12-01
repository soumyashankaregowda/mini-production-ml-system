"""Metric calculations, threshold selection, confusion matrix and PR curves.

Why these metrics (churn = imbalanced, ~26.5 % positives):
* PR-AUC (average precision) - threshold-free ranking quality that focuses on the
  minority class; accuracy and ROC-AUC look optimistic under class skew.
* Recall @ Precision >= 0.50 - the operational metric: of the customers we can
  afford to target, how many true churners do we catch?
* F1-macro - balanced view of both classes at the chosen operating threshold.
* Brier score - reported so probability calibration is visible.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)

from src import config as C


def recall_at_precision(y, scores, min_precision=C.MIN_PRECISION):
    p, r, _ = precision_recall_curve(y, scores)
    ok = p >= min_precision
    return float(r[ok].max()) if ok.any() else 0.0


def select_threshold(y, scores, min_precision=C.MIN_PRECISION) -> float:
    """Highest-recall threshold whose precision is still >= min_precision.

    Selected on the VALIDATION partition only.
    """
    p, r, t = precision_recall_curve(y, scores)
    p, r = p[:-1], r[:-1]               # last point has no threshold
    ok = p >= min_precision
    if not ok.any():
        return 0.5
    best_recall = r[ok].max()
    candidates = t[ok & (r == best_recall)]
    return float(candidates.max())      # most conservative among ties


def bootstrap_pr_auc_ci(y, scores, n_boot=1000, seed=C.RANDOM_STATE):
    """95 % bootstrap confidence interval for PR-AUC (resampling test rows)."""
    rng = np.random.default_rng(seed)
    y, scores = np.asarray(y), np.asarray(scores)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        vals.append(average_precision_score(y[idx], scores[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def compute_metrics(y, scores, threshold) -> dict:
    y_hat = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, y_hat, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)) if len(np.unique(scores)) > 1 else 0.5,
        f"recall_at_p{int(C.MIN_PRECISION*100)}": recall_at_precision(y, scores),
        "threshold": float(threshold),
        "precision": float(precision_score(y, y_hat, zero_division=0)),
        "recall": float(recall_score(y, y_hat, zero_division=0)),
        "f1_pos": float(f1_score(y, y_hat, zero_division=0)),
        "f1_macro": float(f1_score(y, y_hat, average="macro", zero_division=0)),
        "brier": float(brier_score_loss(y, np.clip(scores, 0, 1))),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_pr_curves(y, score_dict: dict, path, title="Precision-Recall (test set)"):
    fig, ax = plt.subplots(figsize=(6, 4.2), dpi=150)
    for name, s in score_dict.items():
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, lw=1.8, label=f"{name} (AP={average_precision_score(y, s):.3f})")
    ax.axhline(y.mean(), ls=":", c="grey", lw=1, label=f"Prior = {y.mean():.3f}")
    ax.axhline(C.MIN_PRECISION, ls="--", c="#c0392b", lw=1, label="Precision floor 0.50")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title(title)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(alpha=.3); ax.legend(fontsize=7.5)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_confusion(y, scores, threshold, path, title):
    cm = confusion_matrix(y, (scores >= threshold).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(3.6, 3.2), dpi=150)
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v}", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1], ["Stay", "Churn"]); ax.set_yticks([0, 1], ["Stay", "Churn"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_feature_importance(names, importances, path, top=12):
    s = pd.Series(importances, index=names).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(6, 3.8), dpi=150)
    ax.barh(s.index, s.values, color="#2e86c1")
    ax.set_xlabel("LightGBM gain importance"); ax.set_title("Top features")
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
