"""Report figures: architecture diagram, inference/fallback flow, drift PSI chart.

Run:  python reports/make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"

C_OFF, C_ART, C_ON, C_BAT, C_MON = "#d6eaf8", "#fdebd0", "#d5f5e3", "#e8daef", "#fadbd8"
EDGE = "#34495e"


def box(ax, x, y, w, h, title, sub="", fc="#fff", fs=9.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
                                fc=fc, ec=EDGE, lw=1.0))
    if sub:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=fs, weight="bold", color="#1b2631")
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=fs - 1.6, color="#2c3e50",
                linespacing=1.15)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, weight="bold", color="#1b2631")


def arrow(ax, p, q, label="", style="-|>", color=EDGE, ls="-", rad=0.0, lfs=6.4, loff=(0, 0.012)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, color=color, lw=1.0,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((p[0] + q[0]) / 2 + loff[0], (p[1] + q[1]) / 2 + loff[1], label, ha="center", va="bottom",
                fontsize=lfs, color="#566573", style="italic")


def lane(ax, y, h, label, fc):
    ax.add_patch(FancyBboxPatch((0.005, y), 0.99, h, boxstyle="round,pad=0.004,rounding_size=0.01",
                                fc=fc, ec="none", alpha=0.35))
    ax.text(0.014, y + h - 0.012, label, fontsize=7.4, weight="bold", color="#5d6d7e", va="top")


def architecture():
    fig, ax = plt.subplots(figsize=(10, 6.4), dpi=200)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    lane(ax, 0.73, 0.26, "OFFLINE TRAINING (python -m src.train)", C_OFF)
    lane(ax, 0.38, 0.33, "SERVING", C_ON)
    lane(ax, 0.01, 0.35, "MONITORING & FEEDBACK LOOP", C_MON)

    W, H = 0.17, 0.12
    box(ax, 0.03, 0.80, W, H, "Ingestion", "IBM Telco CSV (7,043)\nfetch + type cleaning", C_OFF)
    box(ax, 0.235, 0.80, W, H, "Leak-free split", "stratified 60/20/20\nID-disjoint check", C_OFF)
    box(ax, 0.44, 0.80, W, H, "Fit on TRAIN only", "feature eng. + impute\n+ one-hot | baselines\nLightGBM search", C_OFF)
    box(ax, 0.645, 0.80, W, H, "Select on VAL", "PR-AUC model choice\nthreshold: max recall\n@ precision >= 0.50", C_OFF)
    box(ax, 0.85, 0.785, 0.135, 0.15, "Artifacts", "churn_model.joblib\nfallback_logreg.joblib\nmodel_metadata.json\nreference_profile.json", C_ART, fs=7.8)
    for x0, x1 in ((0.20, 0.235), (0.405, 0.44), (0.61, 0.645), (0.815, 0.85)):
        arrow(ax, (x0, 0.86), (x1, 0.86))
    ax.text(0.44, 0.752, "TEST partition scored once, after selection", fontsize=6.4, color="#566573", style="italic")

    box(ax, 0.03, 0.56, 0.14, 0.10, "API client", "JSON over HTTP", "#ffffff")
    box(ax, 0.21, 0.545, 0.20, 0.13, "FastAPI service", "/predict  /predict/batch\n/health  /metrics  /metadata\nPydantic validation (422)", C_ON)
    box(ax, 0.47, 0.50, 0.22, 0.20, "ChurnPredictor", "1 fast path (single record)\n2 LightGBM pipeline\n3 LogReg fallback\n4 heuristic rule\n+ data-quality warnings", C_ON)
    box(ax, 0.03, 0.405, 0.14, 0.10, "Input CSV", "unseen customers", "#ffffff")
    box(ax, 0.21, 0.395, 0.20, 0.12, "predict_batch.py", "chunked, vectorised\nhard-rule rejects\nexit codes 0/1/2", C_BAT)
    box(ax, 0.75, 0.56, 0.20, 0.10, "JSON response", "probability, decision,\nmodel_used, warnings", "#ffffff")
    box(ax, 0.75, 0.405, 0.20, 0.10, "Batch outputs", "scored.csv + rejects.csv\n+ summary.json", "#ffffff")
    arrow(ax, (0.17, 0.61), (0.21, 0.61)); arrow(ax, (0.17, 0.455), (0.21, 0.455))
    arrow(ax, (0.41, 0.61), (0.47, 0.62)); arrow(ax, (0.41, 0.455), (0.47, 0.55))
    arrow(ax, (0.69, 0.62), (0.75, 0.61)); arrow(ax, (0.69, 0.55), (0.75, 0.455))
    arrow(ax, (0.88, 0.785), (0.69, 0.685))
    ax.text(0.80, 0.718, "load at startup", fontsize=6.4, color="#566573", style="italic", rotation=0)

    box(ax, 0.03, 0.10, 0.19, 0.16, "Telemetry", "prediction log (JSON lines)\n/metrics: p50/p95/p99,\nerrors, fallback rate", C_MON)
    box(ax, 0.29, 0.10, 0.21, 0.16, "drift_monitor.py", "PSI per feature + score\nKS test (numeric) vs.\nreference_profile.json", C_MON)
    box(ax, 0.57, 0.10, 0.18, 0.16, "Alert policy", "PSI >= 0.10 WARN\nPSI >= 0.25 ALERT\np99 > 50 ms, 5xx > 1 %", C_MON)
    box(ax, 0.81, 0.10, 0.17, 0.16, "Retrain job", "re-run pipeline,\nchampion/challenger\ngate on PR-AUC", C_MON)
    arrow(ax, (0.22, 0.18), (0.29, 0.18)); arrow(ax, (0.50, 0.18), (0.57, 0.18)); arrow(ax, (0.75, 0.18), (0.81, 0.18))
    arrow(ax, (0.29, 0.395), (0.14, 0.26), ls="--")
    ax.text(0.235, 0.30, "prediction logs,\nrun summaries", fontsize=6.4, color="#566573", style="italic", ha="left")
    arrow(ax, (0.58, 0.50), (0.42, 0.26), ls="--")
    ax.text(0.515, 0.33, "scored batches", fontsize=6.4, color="#566573", style="italic")
    arrow(ax, (0.965, 0.26), (0.965, 0.785), ls="--", color="#c0392b")
    ax.text(0.955, 0.29, "new\nartifacts", fontsize=6.4, color="#c0392b", style="italic", ha="right")
    fig.tight_layout(pad=0.2)
    fig.savefig(FIG / "architecture.png"); plt.close(fig)


def inference_flow():
    fig, ax = plt.subplots(figsize=(10, 2.4), dpi=200)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    y, h, w = 0.42, 0.34, 0.125
    xs = [0.02, 0.185, 0.35, 0.515, 0.68, 0.845]
    items = [("Request", "JSON payload", "#ffffff"),
             ("Pydantic schema", "types, bounds,\nextra=forbid", C_ON),
             ("Fast path", "fitted stats,\nbooster.predict", C_ON),
             ("LightGBM pipeline", "sklearn Pipeline\n(vectorised)", C_ON),
             ("LogReg fallback", "class-weighted\nlinear model", C_ART),
             ("Heuristic rule", "contract, tenure,\nfibre, e-check", C_MON)]
    for x, (t, s, c) in zip(xs, items):
        box(ax, x, y, w, h, t, s, c, fs=10.5)
    for i in range(5):
        arrow(ax, (xs[i] + w, y + h / 2), (xs[i + 1], y + h / 2))
        if i >= 2:
            ax.text((xs[i] + w + xs[i + 1]) / 2, y + h + 0.03, "on error", ha="center", fontsize=8,
                    color="#566573", style="italic")
    arrow(ax, (xs[1] + w / 2, y), (xs[1] + w / 2, 0.08))
    ax.text(xs[1] + w / 2 + 0.008, 0.06, "HTTP 422 + field-level errors", fontsize=9, color="#c0392b", va="center")
    ax.text(xs[2] + w / 2, y - 0.08, "<= 16 rows; larger batches go\nstraight to the vectorised pipeline", fontsize=8,
            color="#566573", ha="center", va="top", style="italic")
    ax.text(0.5, 0.92, "Every 200 response carries model_used, so /health reports 'degraded' when > 5 % of the last 200 "
            "predictions came from a fallback", ha="center", fontsize=8.6, color="#2c3e50")
    fig.tight_layout(pad=0.2)
    fig.savefig(FIG / "inference_flow.png"); plt.close(fig)


def drift_chart():
    t = json.loads((ROOT / "reports" / "drift_test.json").read_text())
    s = json.loads((ROOT / "reports" / "drift_simulated.json").read_text())
    feats = [r["feature"] for r in t["features"]]
    pt = {r["feature"]: r["psi"] for r in t["features"]}
    ps = {r["feature"]: r["psi"] for r in s["features"]}
    feats = sorted(feats, key=lambda f: ps[f])
    feats.append("PREDICTION SCORE")
    pt["PREDICTION SCORE"] = t["prediction_drift"]["psi"]; ps["PREDICTION SCORE"] = s["prediction_drift"]["psi"]
    import numpy as np
    yy = np.arange(len(feats))
    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=170)
    ax.barh(yy + 0.2, [min(pt[f], 1.0) for f in feats], 0.4, color="#5dade2", label="Held-out test vs. train")
    ax.barh(yy - 0.2, [min(ps[f], 1.0) for f in feats], 0.4, color="#e74c3c", label="Simulated drifted batch vs. train")
    ax.axvline(0.10, ls="--", c="#f39c12", lw=1); ax.axvline(0.25, ls="--", c="#c0392b", lw=1)
    ax.text(0.103, len(feats) - 0.45, "WARN 0.10", fontsize=6.5, color="#f39c12")
    ax.text(0.253, len(feats) - 0.45, "ALERT 0.25", fontsize=6.5, color="#c0392b")
    for f, yv in zip(feats, yy):
        if ps[f] > 1.0:
            ax.text(1.0, yv - 0.2, f" {ps[f]:.2f}", va="center", fontsize=6.5)
    ax.set_yticks(yy, feats, fontsize=7); ax.set_xlim(0, 1.12)
    ax.set_xlabel("Population Stability Index (clipped at 1.0)")
    ax.set_title("Feature & prediction drift (PSI)", fontsize=10); ax.legend(fontsize=7, loc="lower right")
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "drift_psi.png"); plt.close(fig)


if __name__ == "__main__":
    architecture(); inference_flow(); drift_chart()
    print("figures written to", FIG)
