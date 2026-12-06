"""Simulate a real-world data shift and version the resulting batch.

The drifted batch is evaluated with the current champion so the drop in
accuracy can be shown in the dashboard before retraining is triggered.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from src.serving.common import file_sha256, load_config, normalization_stats, write_json
from src.serving.evaluation import evaluate_model
from src.serving.registry import ModelRegistry


def apply_shift(raw_images: np.ndarray, shift_type: str, model=None, bounds=None,
                config: dict = None) -> np.ndarray:
    x = torch.tensor(raw_images, dtype=torch.float32)
    if shift_type == "gaussian_noise":
        x = x + torch.randn_like(x) * 0.28
    elif shift_type == "brightness":
        x = x + 0.30
    elif shift_type == "blur":
        x = F.avg_pool2d(x, kernel_size=5, stride=1, padding=2)
    elif shift_type == "occlusion":
        mask = torch.ones_like(x)
        mask[:, :, 8:18, 8:18] = 0.0
        x = x * mask
    elif shift_type == "fgsm":
        if model is None:
            raise ValueError("FGSM shift needs a loaded champion model")
        norm = normalization_stats(config or load_config())
        xn = (x - norm[0]) / norm[1]
        labels = torch.zeros(len(x), dtype=torch.long)
        from src.attacks.adversarial import fgsm_attack
        adv = fgsm_attack(model, xn, labels, epsilon=0.35, bounds=bounds)
        x = adv * norm[1] + norm[0]
    else:
        raise ValueError(f"Unknown shift type: {shift_type}")
    return np.clip(x.numpy(), 0.0, 1.0).astype(np.float32)


def run(config: dict = None, shift_type: str = "gaussian_noise", n_samples: int = 900) -> dict:
    config = config or load_config()
    drift_cfg = config["drift"]
    drift_dir = drift_cfg.get("drifted_dir", "data/drifted")
    os.makedirs(drift_dir, exist_ok=True)

    # Use validation data for the drift EVALUATION batch: the frozen test set is
    # the promotion benchmark and must never be seen during retraining.
    val = np.load(config["data"]["val_file"], allow_pickle=True)
    raw = val["raw_images"][:n_samples]
    labels = val["labels"][:n_samples]
    mean, std = normalization_stats(config)
    bounds = (float(np.min((raw - mean) / std)), float(np.max((raw - mean) / std)))

    registry = ModelRegistry(config)
    champion, version = registry.load_model()

    shifted = apply_shift(raw, shift_type, model=champion, bounds=bounds, config=config)
    normalized = ((shifted - mean) / std).astype(np.float32)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(drift_dir, f"drifted_{stamp}_{shift_type}.npz")
    np.savez_compressed(path, images=normalized, labels=labels,
                        raw_images=shifted,
                        metadata=json.dumps({"shift_type": shift_type, "source": "frozen_test",
                                             "n_samples": int(len(labels)), "champion_version": version}))
    latest = os.path.join(drift_dir, "latest.npz")
    np.savez_compressed(latest, images=normalized, labels=labels, raw_images=shifted,
                        metadata=json.dumps({"shift_type": shift_type, "source": "validation",
                                             "champion_version": version}))

    # A distinct, shifted slice of TRAIN data is used only as retraining input.
    train = np.load(config["data"]["train_file"], allow_pickle=True)
    train_raw = train["raw_images"][:n_samples]
    train_labels = train["labels"][:n_samples]
    train_shifted = apply_shift(train_raw, shift_type, model=champion, bounds=bounds, config=config)
    train_norm = ((train_shifted - mean) / std).astype(np.float32)
    train_batch = os.path.join(drift_dir, "train_augmented.npz")
    np.savez_compressed(train_batch, images=train_norm, labels=train_labels,
                        raw_images=train_shifted,
                        metadata=json.dumps({"shift_type": shift_type, "source": "train"}))

    clean_metrics = evaluate_model(champion, config, test_file=config["gates"]["frozen_test_file"])
    drift_metrics = evaluate_model(champion, config, test_file=latest)
    report = {
        "shift_type": shift_type,
        "batch_file": path,
        "latest_batch": latest,
        "train_batch": train_batch,
        "batch_sha256": file_sha256(latest),
        "champion_version": version,
        "clean_accuracy": clean_metrics["test_clean_accuracy"],
        "drifted_accuracy": drift_metrics["test_clean_accuracy"],
        "accuracy_drop": round(clean_metrics["test_clean_accuracy"] - drift_metrics["test_clean_accuracy"], 4),
        "samples": int(len(labels)),
    }
    write_json("reports/drift_simulation.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--shift-type", default="gaussian_noise")
    parser.add_argument("--samples", type=int, default=900)
    args = parser.parse_args()
    print(json.dumps(run(load_config(args.config), args.shift_type, args.samples), indent=2))


if __name__ == "__main__":
    main()
