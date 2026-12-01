#!/usr/bin/env bash
# Reproduce the full system end-to-end: data -> train -> test -> batch -> drift -> robustness -> benchmark
set -euo pipefail
cd "$(dirname "$0")"
python -m src.data_pipeline
python -m src.train
python -m pytest -q
python -m src.serving.predict_batch --input data/processed/unseen_customers.csv --output outputs/scored_customers.csv
python -m src.drift_monitor
python -m src.drift_monitor --simulate
python -m src.serving.robustness_check
python -m src.serving.benchmark
echo "All steps completed. See artifacts/, reports/ and outputs/."
