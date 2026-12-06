"""
Integration Tests for FastAPI Web Application (api/index.py).
"""

from fastapi.testclient import TestClient
from api.index import app

client = TestClient(app)


def test_dashboard_html_served():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Core ML Customer Support Assistant" in resp.text


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["llm_integrations"] is False
    assert data["knowledge_base_records"] == 12000


def test_metrics_endpoint():
    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert "available" in data


def test_analyze_and_predict_endpoints():
    payload = {
        "message": "Where is my parcel? Tracking says out for delivery.",
        "top_k": 3,
        "include_signals": True,
    }
    for path in ("/api/analyze", "/api/predict"):
        resp = client.post(path, json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["intent"] == "ORDER_DELIVERY_AND_TRACKING"
        assert body["decision"] in ("AUTO_HANDLE", "ESCALATE")
        assert len(body["retrieved_cases"]) == 3
        assert len(body["reply"].strip()) > 0


def test_analyze_escalation_endpoint():
    resp = client.post(
        "/api/analyze",
        json={"message": "My account was hacked! I will contact my lawyer.", "top_k": 2},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"] == "ESCALATE"


def test_batch_endpoint():
    resp = client.post(
        "/api/batch",
        json={
            "messages": [
                "How do I cancel my Prime membership?",
                "My account was hacked and password changed!",
            ],
            "top_k": 2,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 2
    assert len(body["results"]) == 2
    assert body["auto_handle_count"] + body["escalate_count"] == 2
