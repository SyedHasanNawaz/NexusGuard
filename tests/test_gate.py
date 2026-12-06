import numpy as np
import pytest

from src.serving.common import load_config
from src.serving.drift import DriftDetector, psi
from src.serving.evaluation import composite_score, compare_with_benchmark


BENCHMARK = {"metrics": {
    "test_clean_accuracy": 0.96,
    "test_clean_f1": 0.96,
    "test_fgsm_accuracy": 0.75,
    "test_pgd_accuracy": 0.64,
    "latency_ms_per_sample": 0.12,
}}


def test_gate_accepts_equal_candidate():
    verdict = compare_with_benchmark(dict(BENCHMARK["metrics"]), BENCHMARK, load_config())
    assert verdict["passed"] is True
    assert verdict["checks"]["no_regression:test_clean_accuracy"]["passed"] is True


def test_gate_blocks_accuracy_regression():
    candidate = dict(BENCHMARK["metrics"])
    candidate["test_clean_accuracy"] = 0.80
    verdict = compare_with_benchmark(candidate, BENCHMARK, load_config())
    assert verdict["passed"] is False
    assert verdict["checks"]["no_regression:test_clean_accuracy"]["passed"] is False


def test_gate_blocks_excessive_latency():
    candidate = dict(BENCHMARK["metrics"])
    candidate["latency_ms_per_sample"] = 1.0
    verdict = compare_with_benchmark(candidate, BENCHMARK, load_config())
    assert verdict["checks"]["latency_budget"]["passed"] is False


def test_gate_requires_drift_improvement():
    candidate = dict(BENCHMARK["metrics"])
    verdict = compare_with_benchmark(candidate, BENCHMARK, load_config(),
                                     drifted_metrics={"champion_accuracy": 0.85,
                                                      "challenger_accuracy": 0.85})
    assert verdict["checks"]["drifted_accuracy_improvement"]["passed"] is False


def test_composite_score_weights_robustness():
    robust = {"test_clean_accuracy": 0.96, "test_fgsm_accuracy": 0.75, "test_pgd_accuracy": 0.64}
    fragile = {"test_clean_accuracy": 0.96, "test_fgsm_accuracy": 0.20, "test_pgd_accuracy": 0.10}
    assert composite_score(robust) > composite_score(fragile)


def test_psi_zero_for_same_and_positive_for_shift():
    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, 1000)
    assert psi(reference, reference.copy()) == pytest.approx(0.0, abs=1e-6)
    assert psi(reference, reference + 2.0) > 0.25


def test_drift_detector_breaches_after_consecutive_samples():
    rng = np.random.default_rng(1)
    reference = rng.uniform(0, 1, (400, 1, 28, 28)).astype(np.float32)
    shifted = np.clip(reference + 0.5, 0, 1)
    detector = DriftDetector(reference_images=reference,
                             reference_predictions=np.zeros(400, dtype=int))
    for image in shifted[:50]:
        detector.record(image[0], 1)
    first = detector.check()
    assert first["drift_score"] > 0.25
    assert first["breached"] is False  # needs consecutive breaches
    status = detector.check()
    assert status["breached"] is True
