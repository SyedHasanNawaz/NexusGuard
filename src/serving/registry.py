import hashlib
import logging
import os
from typing import Optional, Tuple

import mlflow
import mlflow.pytorch
import torch.nn as nn
from mlflow.tracking import MlflowClient

from src.serving.common import load_config, read_json, tracking_uri as resolve_tracking_uri, write_json

logger = logging.getLogger("Registry")


class ModelRegistry:
    """Thin wrapper around the MLflow Model Registry with alias/rollback support."""

    def __init__(self, config: dict = None, history_path: str = "reports/registry_history.json"):
        self.config = config or load_config()
        mlflow_cfg = self.config["mlflow"]
        self.tracking_uri = resolve_tracking_uri(self.config)
        self.name = mlflow_cfg.get("registered_model_name", "NexusGuard-CNN-Robust")
        self.champion_alias = self.config.get("serving", {}).get("champion_alias", "champion")
        self.history_path = history_path
        mlflow.set_tracking_uri(self.tracking_uri)
        self.client = MlflowClient(tracking_uri=self.tracking_uri)

    def champion_version(self) -> Optional[int]:
        try:
            return int(self.client.get_model_version_by_alias(self.name, self.champion_alias).version)
        except Exception:
            return None

    def artifact_digest(self, version: int) -> str:
        """SHA-256 over the model artifact directory (content + relative paths)."""
        uri = self.client.get_model_version_download_uri(self.name, str(version))
        if not os.path.isdir(uri):
            raise RuntimeError(f"Model artifact directory not found: {uri}")
        digest = hashlib.sha256()
        for root, dirs, files in os.walk(uri):
            dirs.sort()
            for name in sorted(files):
                full = os.path.join(root, name)
                digest.update(os.path.relpath(full, uri).encode())
                with open(full, "rb") as f:
                    for chunk in iter(lambda: f.read(1024 * 1024), b""):
                        digest.update(chunk)
        return digest.hexdigest()

    def verify_integrity(self, version: int) -> bool:
        """Compare the artifact digest with the committed pin; fail closed on mismatch."""
        pins = read_json("reports/model_integrity.json", {}) or {}
        expected = pins.get(str(version)) if isinstance(pins, dict) else None
        if not expected:
            logger.warning(f"No integrity pin for version {version}; run scripts/pin_model_integrity.py")
            return True
        actual = self.artifact_digest(version)
        if actual != expected:
            raise RuntimeError(
                f"MODEL INTEGRITY FAILURE for version {version}: "
                f"expected {expected[:12]}, got {actual[:12]}")
        logger.info(f"Integrity verified for version {version} ({actual[:12]})")
        return True

    def load_model(self, version: int = None) -> Tuple[nn.Module, int]:
        """Load the champion (or an explicit version) as an eval-mode PyTorch module."""
        version = version or self.champion_version()
        if version is None:
            raise RuntimeError(f"No model has alias '{self.champion_alias}' in registry '{self.name}'")
        if self.config.get("security", {}).get("require_model_integrity", False):
            self.verify_integrity(version)
        uri = f"models:/{self.name}/{version}"
        logger.info(f"Loading model {uri}")
        model = mlflow.pytorch.load_model(uri)
        model.eval()
        # MLflow-loaded models may have frozen parameters; attacks need gradients.
        for param in model.parameters():
            param.requires_grad_(True)
        return model, version

    def version_metrics(self, version: int) -> dict:
        """Return logged metrics for the run that produced this registry version."""
        mv = self.client.get_model_version(self.name, str(version))
        run = self.client.get_run(mv.run_id)
        return dict(run.data.metrics)

    def set_champion(self, version: int) -> dict:
        previous = self.champion_version()
        self.client.set_registered_model_alias(self.name, self.champion_alias, str(version))
        history = read_json(self.history_path, {"history": []}) or {"history": []}
        history["history"].append({
            "previous_version": previous,
            "new_version": int(version),
            "alias": self.champion_alias,
        })
        write_json(self.history_path, history)
        logger.info(f"Promoted version {version} to '{self.champion_alias}' (was {previous})")
        return {"previous_version": previous, "new_version": int(version)}

    def rollback(self) -> Optional[int]:
        """Restore the alias to the version immediately before the current one."""
        history = read_json(self.history_path, {"history": []}) or {"history": []}
        entries = history.get("history", [])
        target = next((e.get("previous_version") for e in reversed(entries)
                       if e.get("previous_version") is not None), None)
        if target is None:
            logger.warning("No previous champion recorded; rollback is a no-op")
            return None
        current = self.champion_version()
        self.client.set_registered_model_alias(self.name, self.champion_alias, str(target))
        entries.append({"previous_version": current, "new_version": int(target),
                        "alias": self.champion_alias, "action": "rollback"})
        write_json(self.history_path, {"history": entries})
        logger.info(f"Rolled back champion alias to version {target}")
        return int(target)
