"""Pydantic request / response contracts for the churn API.

Validation policy
-----------------
* Hard reject (HTTP 422): wrong types, negative / non-finite numbers, physically
  impossible values (e.g. tenure > 600 months), unknown fields, empty strings,
  missing *critical* fields (tenure, MonthlyCharges, Contract).
* Soft accept + warning: missing non-critical fields (imputed with training
  statistics), unseen categories (one-hot -> all zeros), numeric values outside
  the training range (model extrapolates; flagged for monitoring).
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Cat = Optional[str]
CAT = dict(default=None, min_length=1, max_length=40)


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, allow_inf_nan=False,
        json_schema_extra={"example": {
            "customerID": "7590-VHVEG", "gender": "Female", "SeniorCitizen": 0,
            "Partner": "Yes", "Dependents": "No", "tenure": 1, "PhoneService": "No",
            "MultipleLines": "No phone service", "InternetService": "DSL",
            "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No",
            "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
            "Contract": "Month-to-month", "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85,
        }},
    )

    customerID: Optional[str] = Field(default=None, max_length=64)
    # --- critical fields (required) ---
    tenure: int = Field(..., ge=0, le=600, description="Months with the company")
    MonthlyCharges: float = Field(..., ge=0, le=10_000)
    Contract: str = Field(..., min_length=1, max_length=40)
    # --- optional fields (imputed if missing) ---
    TotalCharges: Optional[float] = Field(default=None, ge=0, le=1_000_000)
    SeniorCitizen: Optional[Literal[0, 1]] = None
    gender: Cat = Field(**CAT)
    Partner: Cat = Field(**CAT)
    Dependents: Cat = Field(**CAT)
    PhoneService: Cat = Field(**CAT)
    MultipleLines: Cat = Field(**CAT)
    InternetService: Cat = Field(**CAT)
    OnlineSecurity: Cat = Field(**CAT)
    OnlineBackup: Cat = Field(**CAT)
    DeviceProtection: Cat = Field(**CAT)
    TechSupport: Cat = Field(**CAT)
    StreamingTV: Cat = Field(**CAT)
    StreamingMovies: Cat = Field(**CAT)
    PaperlessBilling: Cat = Field(**CAT)
    PaymentMethod: Cat = Field(**CAT)


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instances: list[CustomerFeatures] = Field(..., min_length=1, max_length=1000)


class PredictionResponse(BaseModel):
    customerID: Optional[str]
    churn_probability: float = Field(..., ge=0, le=1)
    churn_prediction: bool
    decision_threshold: float
    model_used: Literal["primary", "fallback_logreg", "heuristic"]
    model_version: str
    warnings: list[str] = []


class BatchResponse(BaseModel):
    predictions: list[PredictionResponse]
    n: int


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "down"]
    primary_model_loaded: bool
    fallback_model_loaded: bool
    model_version: str
    uptime_s: float
