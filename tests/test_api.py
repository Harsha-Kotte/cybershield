from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_root_serves_index_html():
    r = client.get("/")
    assert r.status_code == 200
    assert "CyberShield" in r.text
    assert "<!DOCTYPE html>" in r.text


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


def test_analyze_endpoint_message_only():
    r = client.post("/analyze", json={"text": "You are under digital arrest. Transfer money."})
    assert r.status_code == 200
    body = r.json()
    assert "final_score" in body
    assert body["category"] in ("Low", "Medium", "High")
    assert "message_analysis" in body
    assert "url_analysis" not in body
    assert isinstance(body["reasons"], list)
    assert isinstance(body["recommendations"], list)
    assert "heuristic risk indicator" in body["explanation"]


def test_analyze_endpoint_url_only():
    r = client.post("/analyze", json={"url": "http://sbi-kyc-update.xyz/login"})
    assert r.status_code == 200
    body = r.json()
    assert "final_score" in body
    assert body["category"] in ("Medium", "High")
    assert "url_analysis" in body
    assert "message_analysis" not in body


def test_analyze_endpoint_combined():
    r = client.post(
        "/analyze",
        json={"text": "Click here to claim prize", "url": "http://sbi-kyc-update.xyz/login"},
    )
    assert r.status_code == 200
    body = r.json()
    assert "message_analysis" in body
    assert "url_analysis" in body
    assert 0.0 <= body["final_score"] <= 100.0


def test_analyze_endpoint_rejects_empty_payload():
    assert client.post("/analyze", json={}).status_code == 422


def test_analyze_endpoint_rejects_both_empty_or_whitespace():
    assert client.post("/analyze", json={"text": "", "url": ""}).status_code == 422
    assert client.post("/analyze", json={"text": "   ", "url": "   "}).status_code == 422

