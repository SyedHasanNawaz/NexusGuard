"""Model explanations: SHAP values + class confidence scores.

SHAP GradientExplainer is the primary explainer (it supports this CNN and keeps
the class dimension), with DeepExplainer and a gradient saliency map as
documented fallbacks so the UI always has an attribution to display.
"""
import logging

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger("Explanations")


class ExplanationService:
    def __init__(self, model, config: dict, background_tensor: torch.Tensor = None):
        self.model = model
        self.config = config
        self.device = next(model.parameters()).device
        self.background = background_tensor
        self.explainer = None
        self.method = "gradient_saliency"
        if background_tensor is not None:
            bg = background_tensor.to(self.device)
            for name in ("GradientExplainer", "DeepExplainer"):
                try:
                    import shap
                    self.explainer = getattr(shap, name)(model, bg)
                    self.method = f"shap_{name.lower().replace('explainer', '')}"
                    logger.info(f"SHAP {name} initialised")
                    break
                except Exception as exc:  # pragma: no cover - artifact dependent
                    logger.warning(f"SHAP {name} unavailable ({exc})")
                    self._clear_hooks()
        self.model.eval()

    def _clear_hooks(self):
        for module in self.model.modules():
            module._forward_hooks.clear()
            module._backward_hooks.clear()

    def confidence_scores(self, x: torch.Tensor) -> dict:
        with torch.no_grad():
            probs = F.softmax(self.model(x.to(self.device)), dim=1)
        values = probs.cpu().numpy()[0]
        return {
            "probabilities": [round(float(v), 6) for v in values],
            "predicted_class": int(np.argmax(values)),
            "confidence": round(float(np.max(values)), 6),
        }

    def saliency(self, x: torch.Tensor) -> np.ndarray:
        self._clear_hooks()
        x = x.clone().detach().to(self.device).requires_grad_(True)
        logits = self.model(x)
        score = logits[0, logits.argmax(dim=1).item()]
        score.backward()
        sal = x.grad.abs().detach().cpu().numpy()[0].mean(axis=0)
        denom = sal.max() - sal.min()
        return (sal - sal.min()) / denom if denom > 1e-9 else np.zeros_like(sal)

    @staticmethod
    def _to_2d(values) -> np.ndarray:
        """Normalise SHAP output shapes into a single [H, W] attribution map."""
        if isinstance(values, list):
            arr = np.stack([np.asarray(v) for v in values], axis=-1)
        else:
            arr = np.asarray(values)
        if arr.ndim >= 3 and arr.shape[-1] == 10:  # class axis last
            arr = np.abs(arr).mean(axis=-1)
        arr = np.abs(np.squeeze(arr))
        if arr.ndim == 3:  # channel axis
            arr = arr.mean(axis=0)
        if arr.shape != (28, 28):
            arr = np.resize(arr, (28, 28))
        denom = arr.max() - arr.min()
        return (arr - arr.min()) / denom if denom > 1e-9 else arr

    def explain(self, x: torch.Tensor) -> dict:
        """Return confidence scores plus a 28x28 attribution map."""
        result = self.confidence_scores(x)
        if self.explainer is not None:
            try:
                values = self.explainer.shap_values(x.to(self.device))
                result["shap_values"] = np.round(self._to_2d(values), 6).tolist()
                result["method"] = self.method
                return result
            except Exception as exc:  # pragma: no cover
                logger.warning(f"SHAP explanation failed ({exc}); using saliency")
        result["shap_values"] = np.round(self.saliency(x), 6).tolist()
        result["method"] = "gradient_saliency"
        return result
