# Mini Production ML System - Telco Customer Churn

End-to-end production ML system for **customer churn prediction** (BITS Pilani WILP · ML Model Engineering assignment, Option A).
It covers leak-free preprocessing, baselines vs. LightGBM, artifact serialization, an **online FastAPI service** *and* a **batch CLI**,
empirical latency/throughput profiling, robustness testing, graceful fallback and **PSI/KS drift monitoring**.

| Item | Value |
|---|---|
| Dataset | IBM Telco Customer Churn (7,043 customers, 26.5 % churn) - public, auto-downloaded |
| Production model | LightGBM + validation-tuned decision threshold (0.244) |
| Test PR-AUC | **0.648** (95 % CI 0.594–0.698) vs. 0.265 prior · 0.553 heuristic |
| Recall @ Precision ≥ 0.50 | **0.813** |
| API latency (`POST /predict`, 1 worker, 2 vCPU) | p50 **1.8 ms** · p95 **3.2 ms** · p99 **5.5 ms** |
| Batch throughput (vectorised) | **~106 k rows/s** |

---

## 1. Quickstart

```bash
git clone <this-repo-url> && cd mini-production-ml-system
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # tested on Python 3.13

./run_all.sh          # data -> train -> tests -> batch -> drift -> robustness -> benchmark
```

Or step by step:

```bash
python -m src.data_pipeline      # download + clean + stratified 60/20/20 split -> data/processed/
python -m src.train              # baselines + LightGBM search + threshold -> artifacts/, reports/
python -m pytest -q              # 35 unit/integration tests
```

## 2. Online inference (FastAPI)

```bash
uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
# Swagger UI: http://localhost:8000/docs
```

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "customerID": "7590-VHVEG", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
  "Dependents": "No", "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
  "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No",
  "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
  "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85}'
```

Example response:

```json
{"customerID":"7590-VHVEG","churn_probability":0.668,"churn_prediction":true,"decision_threshold":0.2436,
 "model_used":"primary","model_version":"1.0.0","warnings":[]}
```

Malformed payload → `422 {"error":"invalid_payload","details":[...]}`.

| Endpoint | Purpose |
|---|---|
| `GET /health` | `ok` / `degraded` (primary missing or > 5 % recent fallbacks) |
| `GET /metadata` | model version, threshold, test metrics |
| `GET /metrics` | request/error/fallback counters, rolling p50/p95/p99 |
| `POST /predict` | single customer |
| `POST /predict/batch` | up to 1,000 customers |

Docker (optional): `docker build -t churn-api . && docker run -p 8000:8000 churn-api`

## 3. Batch inference (CLI)

```bash
python -m src.serving.predict_batch \
  --input data/processed/unseen_customers.csv \
  --output outputs/scored_customers.csv
```

Outputs `scored_customers.csv` (customerID, probability, prediction, model_used, warnings),
`scored_customers.rejects.csv` (rows failing hard validation with a reason) and `scored_customers.summary.json`.
Exit codes: `0` ok, `1` runtime failure, `2` bad input/schema.

## 4. Profiling, robustness, drift

```bash
python -m src.serving.benchmark          # -> reports/benchmark.json, figures/latency_hist.png
python -m src.serving.robustness_check   # -> reports/robustness.json (edge cases + fault injection)
python -m src.drift_monitor              # test set vs. training reference (expect OK)
python -m src.drift_monitor --simulate   # synthetic shifted batch (expect ALERT -> retrain)
```

Rebuild the PDF report from the generated results:

```bash
python reports/make_figures.py
python reports/build_report.py --name "Soumya Shankaregowda" --student-id 2025em1200067 \
    --repo https://github.com/soumyashankaregowda/mini-production-ml-system
```

## 5. Repository layout

```
mini-production-ml-system/
├── README.md  requirements.txt  Dockerfile  run_all.sh
├── data/Telco-Customer-Churn.csv         # raw (auto-fetched if missing)
├── artifacts/                            # churn_model.joblib, fallback_logreg.joblib,
│                                         # model_metadata.json, reference_profile.json
├── src/
│   ├── config.py           # feature contract, paths, constants
│   ├── data_pipeline.py    # ingestion, cleaning, leak-free split, preprocessing pipeline
│   ├── baselines.py        # heuristic rule (baseline + last-resort fallback)
│   ├── train.py            # baselines, LightGBM search, threshold tuning, export
│   ├── evaluate.py         # PR-AUC, Recall@P, F1-macro, bootstrap CI, plots
│   ├── drift_monitor.py    # PSI + KS drift report, alert policy
│   └── serving/
│       ├── app.py              # FastAPI service
│       ├── schemas.py          # Pydantic request/response contracts
│       ├── inference.py        # shared predictor, fast path, fallback chain
│       ├── predict_batch.py    # batch CLI
│       ├── benchmark.py        # latency / throughput profiling
│       └── robustness_check.py # edge-case matrix
├── tests/                  # schemas, inference integrity, leakage guard, API, fallback
└── reports/                # metrics.json, benchmark.json, drift_*.json, robustness.json, figures/
```

## 6. Key design decisions

* **Leakage control** - split first; every stateful transform sits inside an sklearn `Pipeline` fitted on train only
  (enforced by `tests/test_inference.py::test_preprocessor_fitted_on_train_only`).
* **Imbalance** - decision threshold tuned on validation (max recall s.t. precision ≥ 0.50); class-weighted loss evaluated as an ablation.
* **One feature contract** - training, API and batch share `config.py` and the same serialized pipeline; parity tests guard train/serve skew.
* **Graceful degradation** - LightGBM → logistic regression → heuristic rule; every response states `model_used`.
