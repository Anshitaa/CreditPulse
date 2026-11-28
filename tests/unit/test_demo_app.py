"""Live demo service: loads the shipped artifacts and serves the public endpoints."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import models.fraud_detector as fd
from demo.app import app


@pytest.fixture(autouse=True)
def demo_artifacts(monkeypatch):
    # Point at the artifacts shipped with the demo, whatever imported the module first.
    monkeypatch.setattr(fd, "MODEL_DIR", Path("demo/artifacts"))
    monkeypatch.setattr(fd, "_calibration", None)


def test_demo_scores_and_logs():
    with TestClient(app) as client:
        assert client.get("/health").json()["model_loaded"] is True

        txn = client.get("/sample").json()
        assert "is_fraud" not in txn  # ground truth never leaks to visitors

        res = client.post("/score", json=txn)
        assert res.status_code == 200
        body = res.json()
        assert body["decision"] in {"CLEAR", "REVIEW", "FRAUD"}
        assert 0 <= body["fraud_risk_score"] <= 100
        assert len(body["top_features"]) == 5

        latest = client.get("/decisions?limit=1").json()[0]
        assert latest["txn_id"] == body["txn_id"] and latest["source"] == "visitor"

        stats = client.get("/stats").json()
        assert sum(stats["bands"].values()) == stats["window"]


def test_demo_rejects_invalid_amount():
    with TestClient(app) as client:
        res = client.post("/score", json={"account_id": "a", "amount": -5})
        assert res.status_code == 422
