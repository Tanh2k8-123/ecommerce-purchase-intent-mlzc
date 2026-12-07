"""Automated FastAPI tests for E-Commerce Purchase Intent API."""

from fastapi.testclient import TestClient

from predict import app


def test_health_and_root():
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["model_loaded"] is True


def test_high_vs_low_intent_predictions():
    with TestClient(app) as client:
        high = client.post(
            "/predict",
            json={
                "administrative": 4,
                "administrative_duration": 120.0,
                "informational": 1,
                "informational_duration": 35.0,
                "product_related": 38,
                "product_related_duration": 1650.0,
                "bounce_rates": 0.002,
                "exit_rates": 0.012,
                "page_values": 45.0,
                "special_day": 0.0,
                "month": "Nov",
                "operating_systems": 2,
                "browser": 2,
                "region": 1,
                "traffic_type": 2,
                "visitor_type": "New_Visitor",
                "weekend": True,
            },
        )
        assert high.status_code == 200
        high_body = high.json()
        assert high_body["will_purchase"] is True
        assert high_body["purchase_probability"] > 0.65

        low = client.post(
            "/predict",
            json={
                "administrative": 0,
                "administrative_duration": 0.0,
                "informational": 0,
                "informational_duration": 0.0,
                "product_related": 2,
                "product_related_duration": 15.0,
                "bounce_rates": 0.18,
                "exit_rates": 0.20,
                "page_values": 0.0,
                "special_day": 0.0,
                "month": "Mar",
                "operating_systems": 3,
                "browser": 2,
                "region": 1,
                "traffic_type": 1,
                "visitor_type": "Returning_Visitor",
                "weekend": False,
            },
        )
        assert low.status_code == 200
        low_body = low.json()
        assert low_body["will_purchase"] is False
        assert low_body["marketing_action"] == "no_action"
        assert high_body["purchase_probability"] > low_body["purchase_probability"]


def test_batch_and_validation_errors():
    with TestClient(app) as client:
        bad_rate = client.post("/predict", json={"bounce_rates": 1.5})
        assert bad_rate.status_code == 422

        bad_month = client.post("/predict", json={"month": "Jan"})
        assert bad_month.status_code == 422

        batch = client.post("/predict/batch", json={"sessions": [{}, {"page_values": 0.0, "exit_rates": 0.2}]})
        assert batch.status_code == 200
        assert batch.json()["count"] == 2

