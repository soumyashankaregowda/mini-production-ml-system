"""Online inference path: FastAPI service.

Run:  uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
Endpoints:
    GET  /health          liveness + readiness (ok / degraded / down)
    GET  /metadata        model version, threshold, test metrics
    GET  /metrics         in-process operational counters + latency percentiles
    POST /predict         single customer
    POST /predict/batch   up to 1000 customers (vectorised)
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.serving.inference import ChurnPredictor
from src.serving.schemas import (BatchRequest, BatchResponse, CustomerFeatures,
                                 HealthResponse, PredictionResponse)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("churn-api")
pred_log = logging.getLogger("prediction-log")   # one JSON line per prediction -> monitoring


class OpsMetrics:
    def __init__(self, window=5000):
        self.started = time.time()
        self.counts = {"requests": 0, "predictions": 0, "validation_errors": 0,
                       "server_errors": 0, "fallback_predictions": 0, "rows_with_warnings": 0}
        self.lat = deque(maxlen=window)
        self.recent_models = deque(maxlen=200)   # rolling window for health

    def fallback_rate(self):
        if not self.recent_models:
            return 0.0
        return sum(m != "primary" for m in self.recent_models) / len(self.recent_models)

    def snapshot(self):
        lat = np.array(self.lat) if self.lat else np.array([0.0])
        return {**self.counts, "fallback_rate_recent": round(self.fallback_rate(), 4), "uptime_s": round(time.time() - self.started, 1),
                "latency_ms": {q: round(float(np.percentile(lat, int(q[1:]))), 3)
                               for q in ("p50", "p95", "p99")}}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = ChurnPredictor()
    app.state.ops = OpsMetrics()
    log.info("model %s loaded (primary=%s, fallback=%s)", app.state.predictor.version,
             app.state.predictor.primary is not None, app.state.predictor.fallback is not None)
    yield


app = FastAPI(title="Churn Prediction Service", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    request.state.request_id = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    try:
        response = await call_next(request)
    except Exception:   # noqa: BLE001
        app.state.ops.counts["server_errors"] += 1
        log.exception("unhandled error")
        response = JSONResponse(status_code=503, content={
            "error": "scoring_unavailable", "detail": "Service temporarily unable to score."})
    ms = (time.perf_counter() - t0) * 1000
    if request.url.path.startswith("/predict"):
        app.state.ops.counts["requests"] += 1
        app.state.ops.lat.append(ms)
    response.headers["x-request-id"] = request.state.request_id
    response.headers["x-latency-ms"] = f"{ms:.3f}"
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    app.state.ops.counts["validation_errors"] += 1
    errors = [{"field": ".".join(str(p) for p in e["loc"][1:]), "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"error": "invalid_payload", "details": errors})


def _score(request: Request, records: list[dict]) -> list[dict]:
    preds = request.app.state.predictor.predict_records(records)
    ops = request.app.state.ops
    ops.counts["predictions"] += len(preds)
    for p in preds:
        ops.counts["fallback_predictions"] += p["model_used"] != "primary"
        ops.recent_models.append(p["model_used"])
        ops.counts["rows_with_warnings"] += bool(p["warnings"])
        pred_log.info(json.dumps({"rid": request.state.request_id, "id": p["customerID"],
                                  "p": p["churn_probability"], "model": p["model_used"],
                                  "warn": p["warnings"]}))
    return preds


@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    pr = request.app.state.predictor
    # degraded if the primary artifact is missing OR >5 % of the last 200 predictions fell back
    ops = request.app.state.ops
    status = "ok" if pr.primary is not None and ops.fallback_rate() <= 0.05 else "degraded"
    return HealthResponse(status=status, primary_model_loaded=pr.primary is not None,
                          fallback_model_loaded=pr.fallback is not None,
                          model_version=pr.version,
                          uptime_s=round(time.time() - request.app.state.ops.started, 1))


@app.get("/metadata")
def metadata(request: Request):
    m = request.app.state.predictor.meta
    return {"model_name": m["model_name"], "model_version": m["model_version"],
            "trained_at_utc": m["trained_at_utc"], "decision_threshold": m["decision_threshold"],
            "threshold_policy": m["threshold_policy"],
            "test_metrics": m["metrics"][m["model_name"]]["test"]}


@app.get("/metrics")
def metrics(request: Request):
    return request.app.state.ops.snapshot()


@app.post("/predict", response_model=PredictionResponse)
def predict(item: CustomerFeatures, request: Request):
    return _score(request, [item.model_dump()])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest, request: Request):
    preds = _score(request, [i.model_dump() for i in batch.instances])
    return {"predictions": preds, "n": len(preds)}
