import logging
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.attacks.adversarial import evaluate_robustness
from src.serving.common import bounds_for_model, load_config

logger = logging.getLogger("Evaluation")


def evaluate_model(model, config: dict = None, test_file: str = None,
                   device: torch.device = None, use_full_set: bool = True) -> dict:
    """Evaluate a model clean + under attack on a fixed NPZ partition."""
    config = config or load_config()
    test_file = test_file or config["gates"]["frozen_test_file"]
    device = device or torch.device("cpu")
    data = np.load(test_file, allow_pickle=True)
    X = torch.tensor(data["images"], dtype=torch.float32)
    y = torch.tensor(data["labels"], dtype=torch.long)
    loader = DataLoader(TensorDataset(X, y), batch_size=128, shuffle=False)

    attacks = config.get("adversarial", {}).get("attacks")
    bounds = bounds_for_model(config)
    max_samples = None if use_full_set else config.get("adversarial", {}).get("eval_samples")

    model.eval()
    preds, targets = [], []
    t0 = time.time()
    with torch.no_grad():
        for batch_X, batch_y in loader:
            out = model(batch_X.to(device))
            preds.extend(out.argmax(dim=1).cpu().numpy())
            targets.extend(batch_y.numpy())
    latency_ms = (time.time() - t0) / max(len(preds), 1) * 1000.0

    robust = evaluate_robustness(model, loader, device, attacks=attacks,
                                 max_samples=max_samples, bounds=bounds)
    result = {
        "test_clean_accuracy": round(float(accuracy_score(targets, preds)), 4),
        "test_clean_f1": round(float(f1_score(targets, preds, average="weighted")), 4),
        "latency_ms_per_sample": round(latency_ms, 3),
        "fgsm_robustness_ratio": robust.get("fgsm_robustness_ratio", 0.0),
        "pgd_robustness_ratio": robust.get("pgd_robustness_ratio", 0.0),
        "total_evaluated": robust["total_evaluated"],
        "test_file": test_file,
    }
    for key in ("fgsm_accuracy", "pgd_accuracy", "cw_l2_accuracy"):
        if key in robust:
            # Align naming with the benchmark keys used by the gate.
            result[f"test_{key}"] = robust[key]
    return result


def composite_score(metrics: dict, config: dict = None) -> float:
    config = config or load_config()
    weights = config.get("registry", {}).get("robustness_weights", {
        "test_clean_accuracy": 0.5,
        "test_fgsm_accuracy": 0.3,
        "test_pgd_accuracy": 0.2,
    })
    score = 0.0
    for key, weight in weights.items():
        score += weight * float(metrics.get(key, 0.0))
    return round(score, 4)


def compare_with_benchmark(candidate: dict, benchmark: dict, config: dict = None,
                           drifted_metrics: dict = None) -> dict:
    """Strict, explainable promotion gate. Any regression blocks release."""
    config = config or load_config()
    tolerance = config.get("gates", {}).get("tolerances", {})
    max_latency_ratio = config.get("gates", {}).get("max_latency_ratio", 1.2)
    min_drift_gain = config.get("gates", {}).get("min_drifted_accuracy_improvement", 0.02)
    ref = benchmark.get("metrics", benchmark)

    checks = {}
    for key, tol in tolerance.items():
        cand = float(candidate.get(key, 0.0))
        base = float(ref.get(key, 0.0))
        checks[f"no_regression:{key}"] = {
            "candidate": cand,
            "benchmark": base,
            "tolerance": tol,
            "passed": cand >= base - tol,
        }

    cand_lat = float(candidate.get("latency_ms_per_sample", 0.0))
    base_lat = float(ref.get("latency_ms_per_sample", cand_lat)) or cand_lat
    checks["latency_budget"] = {
        "candidate": cand_lat,
        "benchmark": base_lat,
        "max_ratio": max_latency_ratio,
        "passed": cand_lat <= base_lat * max_latency_ratio,
    }

    if drifted_metrics is not None:
        champ_drift = float(drifted_metrics.get("champion_accuracy", 0.0))
        cand_drift = float(drifted_metrics.get("challenger_accuracy", 0.0))
        checks["drifted_accuracy_improvement"] = {
            "candidate": cand_drift,
            "champion": champ_drift,
            "minimum_gain": min_drift_gain,
            "passed": (cand_drift - champ_drift) >= min_drift_gain,
        }

    passed = all(c["passed"] for c in checks.values())
    return {"passed": passed, "checks": checks,
            "candidate_score": composite_score(candidate, config),
            "benchmark_score": composite_score(ref, config)}
