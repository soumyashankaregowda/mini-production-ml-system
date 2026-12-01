import pytest
from fastapi.testclient import TestClient

from src.serving.app import app
from src.serving.schemas import CustomerFeatures

VALID = CustomerFeatures.model_config["json_schema_extra"]["example"]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_ok(client):
    r = client.post("/predict", json=VALID)
    body = r.json()
    assert r.status_code == 200
    assert 0 <= body["churn_probability"] <= 1 and body["model_used"] == "primary"
    assert "x-request-id" in r.headers


def test_batch_ok(client):
    r = client.post("/predict/batch", json={"instances": [VALID] * 5})
    assert r.status_code == 200 and r.json()["n"] == 5


@pytest.mark.parametrize("payload", [
    {**VALID, "tenure": "twelve"}, {**VALID, "MonthlyCharges": -1},
    {k: v for k, v in VALID.items() if k != "Contract"}, {**VALID, "hack": True}, {},
])
def test_malformed_rejected_with_422(client, payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 422 and r.json()["error"] == "invalid_payload"


def test_non_json_body(client):
    r = client.post("/predict", content=b"not json", headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_degraded_mode_uses_fallback(client):
    pred = client.app.state.predictor
    saved = pred.primary
    pred.primary = None
    try:
        assert client.get("/health").json()["status"] == "degraded"
        assert client.post("/predict", json=VALID).json()["model_used"] == "fallback_logreg"
    finally:
        pred.primary = saved


def test_metrics_endpoint(client):
    m = client.get("/metrics").json()
    assert m["requests"] >= 1 and "p95" in m["latency_ms"]
