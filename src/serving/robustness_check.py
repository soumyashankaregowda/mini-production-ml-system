"""Edge-case / robustness matrix for the online API (writes reports/robustness.json).

Run:  python -m src.serving.robustness_check
"""
from __future__ import annotations

import json

from fastapi.testclient import TestClient

from src import config as C
from src.serving.app import app
from src.serving.schemas import CustomerFeatures

V = CustomerFeatures.model_config["json_schema_extra"]["example"]
drop = lambda *ks: {k: v for k, v in V.items() if k not in ks}  # noqa: E731

CASES = [
    ("Valid payload", V),
    ("Missing TotalCharges (optional)", drop("TotalCharges")),
    ("Missing 10 optional categoricals", drop(*C.CATEGORICAL_FEATURES[:10])),
    ("Null value in categorical", {**V, "InternetService": None}),
    ("Unseen category PaymentMethod='Crypto'", {**V, "PaymentMethod": "Crypto"}),
    ("Unseen category Contract='Weekly'", {**V, "Contract": "Weekly"}),
    ("Outlier MonthlyCharges=5000 (in bounds)", {**V, "MonthlyCharges": 5000}),
    ("Outlier tenure=500 (in bounds)", {**V, "tenure": 500}),
    ("Impossible tenure=-3", {**V, "tenure": -3}),
    ("Impossible tenure=100000", {**V, "tenure": 100000}),
    ("Wrong type tenure='twelve'", {**V, "tenure": "twelve"}),
    ("Numeric string tenure='12' (coerced)", {**V, "tenure": "12"}),
    ("Missing critical field Contract", drop("Contract")),
    ("Unknown extra field", {**V, "discount_code": "X1"}),
    ("SeniorCitizen=2", {**V, "SeniorCitizen": 2}),
    ("Empty JSON object", {}),
]


def main():
    rows = []
    with TestClient(app) as cli:
        for name, payload in CASES:
            r = cli.post("/predict", json=payload)
            b = r.json()
            rows.append({"case": name, "http": r.status_code,
                         "outcome": (f"scored p={b['churn_probability']:.3f} via {b['model_used']}"
                                     if r.status_code == 200 else
                                     "rejected: " + "; ".join(f"{d['field']}: {d['msg']}" for d in b["details"])),
                         "warnings": b.get("warnings", [])})
        r = cli.post("/predict", content=b"{not-json", headers={"content-type": "application/json"})
        rows.append({"case": "Malformed JSON body", "http": r.status_code, "outcome": "rejected: invalid JSON", "warnings": []})
        # Fault injection: degrade models in-process
        pr = cli.app.state.predictor
        saved = pr.primary, pr.fallback

        class Broken:
            def predict_proba(self, X):
                raise RuntimeError("simulated model crash")
        for label, prim, fb in (("Primary model crashes", Broken(), saved[1]),
                                ("Primary + fallback crash", Broken(), Broken()),
                                ("Primary artifact missing at startup", None, saved[1])):
            pr.primary, pr.fallback = prim, fb
            cli.app.state.ops.recent_models.clear()
            b = cli.post("/predict", json=V).json()
            h = cli.get("/health").json()["status"]
            rows.append({"case": label, "http": 200,
                         "outcome": f"scored p={b['churn_probability']:.3f} via {b['model_used']} (health={h})",
                         "warnings": b["warnings"]})
        pr.primary, pr.fallback = saved
    (C.REPORT_DIR / "robustness.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(f"{r['http']}  {r['case']:<42} {r['outcome']}  {r['warnings']}")


if __name__ == "__main__":
    main()
