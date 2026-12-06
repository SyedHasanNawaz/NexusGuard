"""Prometheus instrumentation for the production serving layer."""
from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST

REQUESTS = Counter(
    "nexusguard_http_requests_total", "HTTP requests", ["method", "path", "status"])
LATENCY = Histogram(
    "nexusguard_http_request_duration_seconds", "Request latency seconds", ["path"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0))
ERRORS = Counter(
    "nexusguard_http_errors_total", "HTTP errors", ["path", "type"])
PREDICTIONS = Counter(
    "nexusguard_predictions_total", "Predictions by class", ["class"])
CONFIDENCE = Histogram(
    "nexusguard_prediction_confidence", "Prediction confidence",
    buckets=(0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0))
DRIFT_SCORE = Gauge("nexusguard_drift_score", "Current rolling drift score")
DRIFT_BREACHES = Counter("nexusguard_drift_breaches_total", "Drift breach alerts")
MODEL_VERSION = Gauge("nexusguard_model_version", "Active champion registry version")
RETRAIN = Counter("nexusguard_retrain_total", "Retraining runs", ["status"])
PROMOTION = Counter("nexusguard_promotions_total", "Promotion decisions", ["status"])
ROLLBACK = Counter("nexusguard_rollback_total", "Rollback decisions")


def prometheus_response():
    from fastapi.responses import Response
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
