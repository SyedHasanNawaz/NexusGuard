import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_and_prometheus(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "healthy"
    assert isinstance(body["model_version"], int)
    assert body["explanation_method"] in ("shap_gradient", "shap_deep", "gradient_saliency")

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "nexusguard_http_requests_total" in metrics.text
    assert "nexusguard_drift_score" in metrics.text


def test_sample_predict_explain(client):
    sample = client.get("/sample?index=0").json()
    assert len(sample["image"]) == 784

    prediction = client.post("/predict", json={"image": sample["image"]})
    assert prediction.status_code == 200
    body = prediction.json()
    assert 0 <= body["predicted_class"] <= 9
    assert len(body["probabilities"]) == 10
    assert 0.0 <= body["confidence"] <= 1.0

    explanation = client.post("/explain", json={"image": sample["image"]})
    assert explanation.status_code == 200
    exp = explanation.json()
    assert len(exp["shap_values"]) == 28
    assert all(len(row) == 28 for row in exp["shap_values"])
    assert exp["method"] in ("shap_gradient", "shap_deep", "gradient_saliency")


def test_attack_simulator(client):
    sample = client.get("/sample?index=1").json()
    for attack in ("FGSM", "PGD", "CW"):
        r = client.post("/attack", json={"image": sample["image"], "attack": attack,
                                          "epsilon": 0.25, "num_iter": 3})
        assert r.status_code == 200
        body = r.json()
        assert body["attack"] == attack
        assert 0 <= body["original"]["predicted_class"] <= 9
        assert len(body["adversarial_image"]) == 28


def test_batch_and_model_info(client):
    sample = client.get("/sample?index=2").json()
    r = client.post("/predict/batch", json={"images": [sample["image"], sample["image"]]})
    assert r.status_code == 200
    assert r.json()["count"] == 2

    info = client.get("/model/info").json()
    assert info["champion_version"] >= 1
    assert "metrics" in info["benchmark"]


def test_invalid_input_rejected(client):
    r = client.post("/predict", json={"image": [0.1] * 10})
    assert r.status_code == 422
