"""Batch inference path: production-style CLI scorer.

Usage:
    python -m src.serving.predict_batch \
        --input data/processed/unseen_customers.csv \
        --output outputs/scored_customers.csv

Behaviour
* Reads the input in chunks (bounded memory), vectorised scoring per chunk.
* Rows that violate hard rules (non-numeric / negative / impossible critical
  values, missing Contract) go to <output>.rejects.csv with a reason - they are
  never silently scored.
* Soft issues (missing optional fields, unseen categories, out-of-range values)
  are scored and listed in the `warnings` column.
* Writes a JSON run summary (<output>.summary.json) and exits non-zero on failure.
Exit codes: 0 ok | 1 runtime failure | 2 bad input file / schema.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src.serving.inference import ChurnPredictor

log = logging.getLogger("predict_batch")
REQUIRED_COLS = [C.ID_COL, "tenure", "MonthlyCharges", "Contract"]


def hard_reject_mask(chunk: pd.DataFrame) -> pd.Series:
    """Mirror of the API's hard-validation rules, vectorised. Returns reason or ''."""
    reason = pd.Series("", index=chunk.index, dtype=object)
    tenure = pd.to_numeric(chunk["tenure"], errors="coerce")
    monthly = pd.to_numeric(chunk["MonthlyCharges"], errors="coerce")
    total = pd.to_numeric(chunk["TotalCharges"], errors="coerce") if "TotalCharges" in chunk else None
    rules = [
        (tenure.isna(), "tenure missing/non-numeric"),
        ((tenure < 0) | (tenure > 600), "tenure out of bounds [0,600]"),
        (monthly.isna() | ~np.isfinite(monthly.fillna(0)), "MonthlyCharges missing/non-numeric"),
        ((monthly < 0) | (monthly > 10_000), "MonthlyCharges out of bounds [0,10000]"),
        (chunk["Contract"].isna() | (chunk["Contract"].astype(str).str.strip() == ""), "Contract missing"),
    ]
    if total is not None:
        rules.append(((total < 0) | (total > 1_000_000), "TotalCharges out of bounds"))
    for mask, msg in rules:
        reason = reason.mask(mask.fillna(False) & (reason == ""), msg)
    return reason


def run(input_path: Path, output_path: Path, chunk_size: int) -> dict:
    t0 = time.perf_counter()
    predictor = ChurnPredictor()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rejects_path = output_path.with_suffix(".rejects.csv")
    header = pd.read_csv(input_path, nrows=0).columns
    missing_req = [c for c in REQUIRED_COLS if c not in header]
    if missing_req:
        raise SystemExit(f"[schema] input missing required columns: {missing_req}")
    absent_opt = [c for c in C.RAW_FEATURES if c not in header]
    if absent_opt:
        log.warning("optional columns absent - will be imputed: %s", absent_opt)

    stats = {"rows_in": 0, "rows_scored": 0, "rows_rejected": 0, "rows_with_warnings": 0,
             "model_used": {}, "predicted_churn": 0}
    first = True
    for chunk in pd.read_csv(input_path, chunksize=chunk_size, dtype={C.ID_COL: str}):
        stats["rows_in"] += len(chunk)
        reason = hard_reject_mask(chunk)
        bad = reason != ""
        if bad.any():
            chunk.loc[bad].assign(reject_reason=reason[bad]).to_csv(
                rejects_path, mode="w" if stats["rows_rejected"] == 0 else "a",
                header=stats["rows_rejected"] == 0, index=False)
            stats["rows_rejected"] += int(bad.sum())
        good = chunk.loc[~bad].reset_index(drop=True)
        if good.empty:
            continue
        X = predictor.to_frame(good.to_dict("records"))
        preds = predictor.predict_frame(X)
        warns = predictor.input_warnings(X)
        out = pd.DataFrame({
            C.ID_COL: X[C.ID_COL].to_numpy(),
            "churn_probability": preds["churn_probability"].round(6).to_numpy(),
            "churn_prediction": preds["churn_prediction"].astype(int).to_numpy(),
            "model_used": preds["model_used"].to_numpy(),
            "model_version": predictor.version,
            "warnings": [";".join(w) for w in warns],
        })
        out.to_csv(output_path, mode="w" if first else "a", header=first, index=False)
        first = False
        stats["rows_scored"] += len(out)
        stats["rows_with_warnings"] += int((out["warnings"] != "").sum())
        stats["predicted_churn"] += int(out["churn_prediction"].sum())
        for k, v in out["model_used"].value_counts().items():
            stats["model_used"][k] = stats["model_used"].get(k, 0) + int(v)
        log.info("chunk done: scored=%d rejected=%d", len(out), int(bad.sum()))

    elapsed = time.perf_counter() - t0
    stats.update({"input": str(input_path), "output": str(output_path),
                  "elapsed_s": round(elapsed, 4),
                  "throughput_rows_per_s": round(stats["rows_in"] / elapsed, 1) if elapsed else None,
                  "model_version": predictor.version, "status": "success"})
    output_path.with_suffix(".summary.json").write_text(json.dumps(stats, indent=2))
    return stats


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    ap = argparse.ArgumentParser(description="Batch churn scoring")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--chunk-size", type=int, default=50_000)
    a = ap.parse_args(argv)
    if not a.input.exists():
        log.error("input file not found: %s", a.input)
        return 2
    try:
        stats = run(a.input, a.output, a.chunk_size)
    except SystemExit as e:
        log.error(str(e)); return 2
    except Exception:   # noqa: BLE001
        log.exception("batch run failed"); return 1
    log.info("SUMMARY %s", json.dumps(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
