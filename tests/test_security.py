import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.serving.registry import ModelRegistry
from src.serving.security import RateLimitMiddleware, audit, scan_source


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_security_headers(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    assert "default-src 'self'" in r.headers["content-security-policy"]
    assert r.headers["referrer-policy"] == "no-referrer"
    assert "max-age=" in r.headers["strict-transport-security"]


def test_api_key_enforced_on_writes(client, monkeypatch):
    monkeypatch.setenv("NEXUSGUARD_API_KEY", "test-secret-value-1234567890")
    assert client.post("/reload", json={}).status_code == 401
    ok = client.post("/reload", json={}, headers={"X-API-Key": "test-secret-value-1234567890"})
    assert ok.status_code == 200
    monkeypatch.delenv("NEXUSGUARD_API_KEY")


def test_input_validation(client):
    assert client.post("/predict", json={"image": [0.1] * 10}).status_code == 422
    assert client.post("/predict", json={"image": [9.9] * 784}).status_code == 422
    sample = client.get("/sample?index=0").json()
    assert client.post("/predict", json={"image": sample["image"]}).status_code == 200


def test_suspicion_endpoint(client):
    sample = client.get("/sample?index=0").json()
    r = client.post("/security/scan", json={"image": sample["image"]})
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["suspicion_score"] <= 1.0
    assert isinstance(body["suspicious"], bool)
    assert isinstance(body["prediction_flipped_under_smoothing"], bool)


def test_prediction_includes_security_block(client):
    sample = client.get("/sample?index=0").json()
    body = client.post("/predict", json={"image": sample["image"]}).json()
    assert "security" in body
    assert "suspicion_score" in body["security"]


def test_static_scan_detects_secrets_and_avoids_eval_false_positive(tmp_path):
    # Assembled at runtime so the scanner does not flag this test fixture itself.
    fake_key = "AKIA" + "1234567890ABCDEF"
    (tmp_path / "bad.py").write_text(f'KEY = "{fake_key}"\n')
    (tmp_path / "good.py").write_text("model.eval()\n")
    findings = scan_source(str(tmp_path))
    assert any(f["type"] == "aws_access_key" and f["file"].endswith("bad.py") for f in findings)
    assert not any(f["file"].endswith("good.py") for f in findings)


def test_rate_limit_blocks_excess_requests():
    async def inner_app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    middleware = RateLimitMiddleware(inner_app, {
        "security": {"rate_limit_per_minute": 2, "rate_limit_window_seconds": 60}})

    async def run():
        statuses = []
        for _ in range(3):
            sent = []

            async def send(message, sent=sent):
                sent.append(message)

            await middleware({"type": "http", "path": "/predict", "headers": [],
                              "client": ("1.2.3.4", 1)}, None, send)
            statuses.append(sent[0]["status"])
        return statuses

    assert asyncio.run(run()) == [200, 200, 429]


def test_audit_log_is_structured(tmp_path):
    path = tmp_path / "audit.log"
    audit("unit_test", {"value": 1}, path=str(path))
    record = json.loads(path.read_text().strip())
    assert record["action"] == "unit_test"
    assert record["detail"]["value"] == 1


def test_model_integrity_pin_enforced(monkeypatch):
    registry = ModelRegistry()
    version = registry.champion_version()
    pins = {str(version): "expected-digest"}
    monkeypatch.setattr("src.serving.registry.read_json", lambda p, default=None: pins)
    monkeypatch.setattr(registry, "artifact_digest", lambda v: "expected-digest")
    assert registry.verify_integrity(version) is True
    monkeypatch.setattr(registry, "artifact_digest", lambda v: "tampered")
    with pytest.raises(RuntimeError, match="INTEGRITY"):
        registry.verify_integrity(version)
