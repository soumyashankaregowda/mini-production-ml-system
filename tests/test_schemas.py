import pytest
from pydantic import ValidationError

from src.serving.schemas import BatchRequest, CustomerFeatures

VALID = CustomerFeatures.model_config["json_schema_extra"]["example"]


def test_valid_payload_parses():
    assert CustomerFeatures(**VALID).tenure == 1


def test_optional_fields_may_be_missing():
    m = CustomerFeatures(tenure=5, MonthlyCharges=70.0, Contract="One year")
    assert m.TotalCharges is None and m.PaymentMethod is None


@pytest.mark.parametrize("patch", [
    {"tenure": -1}, {"tenure": 10_000}, {"MonthlyCharges": "abc"},
    {"MonthlyCharges": -5}, {"TotalCharges": -1}, {"SeniorCitizen": 3},
    {"Contract": ""}, {"unknown_field": 1}, {"gender": "x" * 100},
])
def test_hard_rejects(patch):
    with pytest.raises(ValidationError):
        CustomerFeatures(**{**VALID, **patch})


@pytest.mark.parametrize("missing", ["tenure", "MonthlyCharges", "Contract"])
def test_critical_fields_required(missing):
    with pytest.raises(ValidationError):
        CustomerFeatures(**{k: v for k, v in VALID.items() if k != missing})


def test_non_finite_rejected():
    with pytest.raises(ValidationError):
        CustomerFeatures(**{**VALID, "MonthlyCharges": float("inf")})


def test_batch_limits():
    with pytest.raises(ValidationError):
        BatchRequest(instances=[])
    with pytest.raises(ValidationError):
        BatchRequest(instances=[VALID] * 1001)
