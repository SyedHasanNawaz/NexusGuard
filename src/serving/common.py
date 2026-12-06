import json
import os
from pathlib import Path

import numpy as np
import yaml


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def tracking_uri(config: dict) -> str:
    """Environment override lets the same config work locally and in containers."""
    return os.getenv("MLFLOW_TRACKING_URI") or config.get("mlflow", {}).get(
        "tracking_uri", "sqlite:///mlflow.db")


def file_sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def split_metadata(config: dict, split: str = "train") -> dict:
    key = f"{split}_file"
    path = config["data"][key]
    data = np.load(path, allow_pickle=True)
    return json.loads(str(data["metadata"]))


def normalization_stats(config: dict) -> tuple:
    """The exact train-only statistics used when the splits were built."""
    meta = split_metadata(config, "train")
    return float(meta["train_mean"]), float(meta["train_std"])


def bounds_for_model(config: dict) -> tuple:
    """Observed normalised pixel range; adversarial inputs must stay inside it."""
    meta = split_metadata(config, "train")
    return float(meta["pixel_min_normalized"]), float(meta["pixel_max_normalized"])


def read_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    with open(path, "r") as f:
        return json.load(f)


def write_json(path: str, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
