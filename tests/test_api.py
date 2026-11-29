from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_analyze_message_returns_expected_fields():
    r = client.post("/analyze/message", json={"text": "You are under digital arrest. Stay on this video call."})
    assert r.status_code == 200
    body = r.json()
    assert body["category"] == "digital_arrest"
    assert 0.0 <= body["message_score"] <= 1.0


def test_empty_text_rejected():
    assert client.post("/analyze/message", json={"text": ""}).status_code == 422


def test_analyze_url_returns_expected_fields():
    r = client.post("/analyze/url", json={"url": "http://sbi-kyc-update.xyz/login"})
    assert r.status_code == 200
    body = r.json()
    assert body["valid"] is True and body["rule_score"] >= 0.4
    assert 0.0 <= body["url_score"] <= 1.0


def test_url_endpoint_handles_non_url_text():
    r = client.post("/analyze/url", json={"url": "hello there"})
    assert r.status_code == 200 and r.json()["valid"] is False


def test_empty_url_rejected():
    assert client.post("/analyze/url", json={"url": ""}).status_code == 422
