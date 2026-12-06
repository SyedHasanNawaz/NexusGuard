"""Input and prediction drift detection (PSI + Evidently report export)."""
import logging
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from src.serving.common import load_config

logger = logging.getLogger("Drift")


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between two 1-D samples."""
    if len(reference) == 0 or len(current) == 0:
        return 0.0
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    r = np.histogram(reference, bins=edges)[0].astype(float) / len(reference)
    c = np.histogram(current, bins=edges)[0].astype(float) / len(current)
    r = np.clip(r, 1e-6, None)
    c = np.clip(c, 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))


def pooled_features(images: np.ndarray) -> np.ndarray:
    """Downsample [N,1,28,28] to [N,49] stable features for drift monitoring."""
    x = torch.tensor(images, dtype=torch.float32)
    pooled = F.adaptive_avg_pool2d(x, (7, 7))
    return pooled.reshape(len(images), -1).numpy()


class DriftDetector:
    def __init__(self, config: dict = None, reference_images: np.ndarray = None,
                 reference_predictions: np.ndarray = None):
        self.config = config or load_config()
        cfg = self.config["drift"]
        self.window = int(cfg.get("rolling_window", 200))
        self.threshold = float(cfg.get("psi_threshold", 0.25))
        self.required_breaches = int(cfg.get("min_consecutive_breaches", 2))
        self.reference = pooled_features(reference_images) if reference_images is not None else None
        self.reference_pred = (Counter(reference_predictions.tolist())
                               if reference_predictions is not None else None)
        self.inputs = []
        self.predictions = []
        self.consecutive = 0

    def record(self, image: np.ndarray, prediction: int) -> None:
        self.inputs.append(image)
        self.predictions.append(int(prediction))
        if len(self.inputs) > self.window:
            self.inputs.pop(0)
            self.predictions.pop(0)

    def check(self) -> dict:
        if self.reference is None or len(self.inputs) < 10:
            return {"drift_score": 0.0, "breached": False, "consecutive": self.consecutive,
                    "samples": len(self.inputs), "reason": "insufficient_data"}
        current = pooled_features(np.stack(self.inputs))
        input_psi = max(
            psi(self.reference[:, i], current[:, i])
            for i in range(self.reference.shape[1])
        )
        pred_psi = 0.0
        if self.reference_pred is not None:
            classes = range(10)
            ref_p = np.array([self.reference_pred.get(c, 0) + 1 for c in classes], dtype=float)
            ref_p /= ref_p.sum()
            cur_counts = Counter(self.predictions)
            cur_p = np.array([cur_counts.get(c, 0) + 1 for c in classes], dtype=float)
            cur_p /= cur_p.sum()
            # Categorical PSI: sum over classes of (current - reference) * log ratio.
            pred_psi = float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))
        score = round(max(input_psi, pred_psi), 6)
        if score >= self.threshold:
            self.consecutive += 1
        else:
            self.consecutive = 0
        return {
            "drift_score": score,
            "input_psi": round(float(input_psi), 6),
            "prediction_psi": round(float(pred_psi), 6),
            "threshold": self.threshold,
            "breached": self.consecutive >= self.required_breaches,
            "consecutive": self.consecutive,
            "samples": len(self.inputs),
        }

    def reset(self) -> None:
        self.inputs.clear()
        self.predictions.clear()
        self.consecutive = 0

    def export_report(self, path: str = None) -> str:
        """Write an Evidently HTML drift report (with a plain HTML fallback)."""
        path = path or self.config["drift"].get("report_path", "reports/drift_report.html")
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if self.reference is not None and len(self.inputs) >= 10:
            try:
                import pandas as pd
                from evidently import ColumnMapping
                from evidently.report import Report
                from evidently.metrics import DataDriftTable
                ref = pd.DataFrame(self.reference, columns=[f"f{i}" for i in range(self.reference.shape[1])])
                cur = pd.DataFrame(pooled_features(np.stack(self.inputs)),
                                   columns=[f"f{i}" for i in range(self.reference.shape[1])])
                report = Report(metrics=[DataDriftTable()])
                report.run(reference_data=ref, current_data=cur,
                           column_mapping=ColumnMapping())
                report.save_html(path)
                return path
            except Exception as exc:  # pragma: no cover
                logger.warning(f"Evidently report failed ({exc}); writing simple report")
        status = self.check()
        with open(path, "w") as f:
            f.write("<html><head><title>NexusGuard Drift Report</title></head><body>")
            f.write("<h1>NexusGuard Input / Prediction Drift</h1>")
            for key, value in status.items():
                f.write(f"<p><b>{key}</b>: {value}</p>")
            f.write("</body></html>")
        return path
