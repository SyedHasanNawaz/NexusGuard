"""NexusGuard production inference API with explanations, drift monitoring and
a closed-loop retraining controller."""
import asyncio
import io
import os
import secrets
import threading
import time
import uuid
from contextlib import asynccontextmanager

import numpy as np
import torch
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field, field_validator

from src.attacks.adversarial import generate_adversarial
from src.serving.common import bounds_for_model, load_config, normalization_stats, read_json
from src.serving.drift import DriftDetector
from src.serving.explanations import ExplanationService
from src.serving.metrics import (
    CONFIDENCE, DRIFT_BREACHES, DRIFT_SCORE, ERRORS, LATENCY, MODEL_VERSION,
    PREDICTIONS, PROMOTION, REQUESTS, RETRAIN, ROLLBACK, prometheus_response,
)
from src.serving.registry import ModelRegistry
from src.serving.security import (
    RateLimitMiddleware, SecurityHeadersMiddleware, adversarial_suspicion,
    api_key_fingerprint, audit,
)

CONFIG_PATH = os.getenv("NEXUSGUARD_CONFIG", "configs/config.yaml")
CONFIG = load_config(CONFIG_PATH)
START_TIME = time.time()
_state = {}


class ServingState:
    def __init__(self, config):
        self.config = config
        self.registry = ModelRegistry(config)
        self.lock = threading.Lock()
        self.jobs = {}
        self.last_drift = {"drift_score": 0.0, "breached": False}
        self.reload()

    def reload(self):
        with self.lock:
            model, version = self.registry.load_model()
            mean, std = normalization_stats(self.config)
            train = np.load(self.config["data"]["train_file"], allow_pickle=True)
            bg_count = int(self.config.get("serving", {}).get("shap_background_samples", 100))
            background = torch.tensor(train["images"][:bg_count], dtype=torch.float32)
            self.explainer = ExplanationService(model, self.config, background)
            self.model = self.explainer.model
            self.version = version
            self.mean, self.std = mean, std
            self.bounds = bounds_for_model(self.config)
            val = np.load(self.config["data"]["val_file"], allow_pickle=True)
            x_val = torch.tensor(val["images"][:500], dtype=torch.float32)
            with torch.no_grad():
                ref_pred = self.model(x_val).argmax(dim=1).numpy()
            self.drift = DriftDetector(
                self.config,
                reference_images=train["images"][: self.drift_window()],
                reference_predictions=ref_pred,
            )
            MODEL_VERSION.set(version)

    def drift_window(self):
        return int(self.config.get("drift", {}).get("rolling_window", 200)) * 5

    def to_tensor(self, image) -> torch.Tensor:
        arr = np.asarray(image, dtype=np.float32).reshape(1, 1, 28, 28)
        # Accept raw [0,1] pixels or already-normalised tensors from the splits.
        if arr.min() >= 0.0 and arr.max() <= 1.0:
            arr = (arr - self.mean) / self.std
        return torch.tensor(arr, dtype=torch.float32)

    def to_display(self, tensor: torch.Tensor) -> np.ndarray:
        arr = tensor.detach().cpu().numpy().reshape(28, 28)
        return np.clip(arr * self.std + self.mean, 0.0, 1.0)

    def _observe(self, x: torch.Tensor, prediction: int):
        self.drift.record(x.detach().cpu().numpy().reshape(28, 28), prediction)
        self.last_drift = self.drift.check()
        DRIFT_SCORE.set(self.last_drift["drift_score"])
        if self.last_drift["breached"]:
            DRIFT_BREACHES.inc()

    def predict_tensor(self, x: torch.Tensor) -> dict:
        scores = self.explainer.confidence_scores(x)
        self._observe(x, scores["predicted_class"])
        PREDICTIONS.labels(str(scores["predicted_class"])).inc()
        CONFIDENCE.observe(scores["confidence"])
        return scores

    def explain_input(self, x: torch.Tensor) -> dict:
        result = self.explainer.explain(x)
        self._observe(x, result["predicted_class"])
        return result


class PixelPayload(BaseModel):
    """Validated image input: 784 finite floats supplied under any supported key."""
    image: list[float] | None = None
    flat: list[float] | None = None
    pixels: list[float] | None = None

    @property
    def values(self):
        for candidate in (self.image, self.flat, self.pixels):
            if candidate is not None:
                return candidate
        return None

    @field_validator("image", "flat", "pixels")
    @classmethod
    def validate_pixels(cls, values):
        if values is None:
            return values
        if len(values) != 784:
            raise ValueError("expected exactly 784 pixel values")
        if not all(-5.0 <= v <= 5.0 for v in values):
            raise ValueError("pixel values must be within [-5, 5]")
        return values


class AttackPayload(PixelPayload):
    attack: str = Field(default="FGSM", pattern="^(FGSM|PGD|CW|CW_L2)$")
    epsilon: float = Field(default=0.25, ge=0.0, le=1.0)
    alpha: float = Field(default=0.02, ge=0.0, le=1.0)
    num_iter: int = Field(default=10, ge=1, le=100)


class BatchPayload(BaseModel):
    images: list[list[float]] = Field(min_length=1)


def require_api_key(x_api_key: str = Header(default=None)):
    expected = os.getenv("NEXUSGUARD_API_KEY")
    if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="Valid X-API-Key header required")
    return True


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = load_config(CONFIG_PATH)
    _state["state"] = ServingState(config)
    interval = int(config.get("serving", {}).get("alias_poll_interval_seconds", 15))

    async def watch_alias():
        while True:
            await asyncio.sleep(interval)
            try:
                state = _state["state"]
                current = state.registry.champion_version()
                if current and current != state.version:
                    state.reload()
            except Exception as exc:  # pragma: no cover
                print(f"[alias-watch] {exc}")

    _state["watcher"] = asyncio.create_task(watch_alias())
    yield
    _state["watcher"].cancel()


app = FastAPI(title="NexusGuard Serving API", version="2.0.0", lifespan=lifespan)
app.add_middleware(SecurityHeadersMiddleware, config=CONFIG)
app.add_middleware(RateLimitMiddleware, config=CONFIG)
APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR = os.path.join(APP_DIR, "api", "static")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def observe(request: Request, call_next):
    path = request.url.path
    status = 500
    t0 = time.time()
    try:
        response = await call_next(request)
        status = response.status_code
        if status >= 500:
            ERRORS.labels(path, f"http_{status}").inc()
        return response
    except Exception as exc:
        ERRORS.labels(path, type(exc).__name__).inc()
        raise
    finally:
        REQUESTS.labels(request.method, path, str(status)).inc()
        LATENCY.labels(path).observe(time.time() - t0)


def state() -> ServingState:
    return _state["state"]


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/health")
def health():
    s = state()
    return {
        "status": "healthy",
        "model_version": s.version,
        "champion_alias": s.registry.champion_alias,
        "explanation_method": s.explainer.method,
        "drift": s.last_drift,
        "uptime_seconds": round(time.time() - START_TIME, 2),
    }


@app.get("/metrics")
def metrics():
    return prometheus_response()


@app.get("/ui-config")
def ui_config():
    """Tell the UI whether an API key is required, so the field stays hidden otherwise."""
    return {"api_key_required": bool(os.getenv("NEXUSGUARD_API_KEY"))}


@app.get("/model/info")
def model_info():
    s = state()
    return {
        "model_name": s.registry.name,
        "champion_version": s.version,
        "metrics": s.registry.version_metrics(s.version),
        "benchmark": read_json(s.config["gates"]["benchmark_file"]),
        "promotion_decision": read_json("reports/promotion_decision.json"),
    }


@app.get("/sample")
def sample(index: int = 0):
    """Return a labelled test digit for quick demos and UI prefill."""
    s = state()
    test = np.load(s.config["gates"]["frozen_test_file"], allow_pickle=True)
    idx = max(0, min(index, len(test["raw_images"]) - 1))
    return {
        "image": np.asarray(test["raw_images"][idx], dtype=np.float32).reshape(784).tolist(),
        "label": int(test["labels"][idx]),
        "index": idx,
    }


@app.post("/predict")
def predict(payload: PixelPayload):
    s = state()
    if payload.values is None:
        raise HTTPException(400, "Provide 'image' (28x28), 'flat' (784) or 'pixels'")
    arr = np.asarray(payload.values, dtype=np.float32)
    x = s.to_tensor(arr)
    result = s.predict_tensor(x)
    result["security"] = adversarial_suspicion(s.model, x)
    return result


@app.post("/predict/upload")
async def predict_upload(file: UploadFile = File(...)):
    s = state()
    limit = int(CONFIG.get("security", {}).get("max_upload_bytes", 2 * 1024 * 1024))
    content = await file.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(413, f"Upload exceeds {limit} bytes")
    Image.MAX_IMAGE_PIXELS = 20_000_000  # decompression-bomb guard
    try:
        img = Image.open(io.BytesIO(content))
        if img.format not in {"PNG", "JPEG", "WEBP", "BMP"}:
            raise HTTPException(415, f"Unsupported image format: {img.format}")
        img = img.convert("L").resize((28, 28))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, f"Invalid image: {exc}")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    x = s.to_tensor(arr)
    result = s.predict_tensor(x)
    result["security"] = adversarial_suspicion(s.model, x)
    return result


@app.post("/security/scan")
def security_scan(payload: PixelPayload):
    """Score an input for adversarial instability without changing drift state."""
    s = state()
    if payload.values is None:
        raise HTTPException(400, "Provide 784 pixel values")
    x = s.to_tensor(np.asarray(payload.values, dtype=np.float32))
    return adversarial_suspicion(s.model, x, device=x.device)


@app.post("/explain")
def explain(payload: PixelPayload):
    s = state()
    if payload.values is None:
        raise HTTPException(400, "Provide 784 pixel values")
    arr = np.asarray(payload.values, dtype=np.float32)
    if arr.size != 784:
        raise HTTPException(400, "Provide 784 pixel values")
    x = s.to_tensor(arr)
    return s.explain_input(x)


@app.post("/attack")
def attack(payload: AttackPayload):
    s = state()
    if payload.values is None:
        raise HTTPException(400, "Provide 784 pixel values")
    arr = np.asarray(payload.values, dtype=np.float32)
    if arr.size != 784:
        raise HTTPException(400, "Provide 784 pixel values")
    name = payload.attack.upper()
    kwargs = {"epsilon": payload.epsilon, "alpha": payload.alpha,
              "num_iter": payload.num_iter}
    x = s.to_tensor(arr)
    original = s.explainer.confidence_scores(x)
    with torch.no_grad():
        adv = generate_adversarial(s.model, x, torch.tensor([original["predicted_class"]]),
                                   name, bounds=s.bounds, **kwargs)
    adversarial = s.explainer.confidence_scores(adv)
    return {
        "attack": name,
        "epsilon": kwargs["epsilon"],
        "original": original,
        "adversarial": adversarial,
        "prediction_changed": original["predicted_class"] != adversarial["predicted_class"],
        "confidence_drop": round(original["confidence"] - adversarial["confidence"], 6),
        "adversarial_image": s.to_display(adv).round(4).tolist(),
        "security": adversarial_suspicion(s.model, adv),
    }


@app.post("/predict/batch")
def predict_batch(payload: BatchPayload):
    s = state()
    max_batch = int(s.config.get("serving", {}).get("max_batch_size", 256))
    images = payload.images[:max_batch]
    results = []
    for image in images:
        arr = np.asarray(image, dtype=np.float32)
        if arr.size == 784:
            results.append(s.predict_tensor(s.to_tensor(arr)))
    return {"count": len(results), "predictions": results, "drift": s.last_drift}


@app.post("/drift/check")
def drift_check(export: bool = False):
    s = state()
    status = s.drift.check()
    s.last_drift = status
    DRIFT_SCORE.set(status["drift_score"])
    if status["breached"]:
        DRIFT_BREACHES.inc()
    result = dict(status)
    if export:
        result["report_path"] = s.drift.export_report()
    return result


@app.post("/alerts/drift", dependencies=[Depends(require_api_key)])
async def drift_alert(payload: dict, x_api_key: str = Header(default=None)):
    """Alertmanager webhook: start the closed loop when a drift alert fires."""
    status = str(payload.get("status", "firing")).lower()
    if status != "firing":
        return {"accepted": False, "reason": "resolved"}
    audit("drift_alert", {"status": status, "shift_type": payload.get("shift_type"),
                          "key_fingerprint": api_key_fingerprint(x_api_key)})
    return start_retraining(payload.get("shift_type"))


@app.post("/demo/simulate-drift", dependencies=[Depends(require_api_key)])
def simulate_drift(payload: dict = None):
    from scripts.simulate_drift import run as run_simulation
    payload = payload or {}
    s = state()
    report = run_simulation(s.config, payload.get("shift_type", "gaussian_noise"),
                            int(payload.get("samples", 900)))
    # Feed the shifted inputs through the live service so the drift detector
    # and Prometheus gauge observe the shift (and Alertmanager can fire).
    drifted = np.load(report["latest_batch"], allow_pickle=True)
    for image in drifted["raw_images"][:100]:
        s.predict_tensor(s.to_tensor(image))
    report["drift"] = s.last_drift
    audit("simulate_drift", {"shift_type": payload.get("shift_type", "gaussian_noise"),
                             "accuracy_drop": report["accuracy_drop"]})
    return report


def start_retraining(shift_type=None):
    s = state()
    job_id = uuid.uuid4().hex[:12]
    log_path = f"reports/retrain_{job_id}.log"
    s.jobs[job_id] = {"status": "running", "log": log_path, "result": None}
    os.makedirs("reports", exist_ok=True)
    audit("retraining_started", {"job_id": job_id, "shift_type": shift_type})

    def worker():
        try:
            with open(log_path, "w") as log_file:
                def log(message):
                    log_file.write(f"{message}\n")
                    log_file.flush()
                from scripts.retrain_challenger import run as run_retraining
                result = run_retraining(s.config, shift_type, log=log)
            s.jobs[job_id].update({"status": "completed", "result": result})
            RETRAIN.labels("success" if result["decision"]["verdict"]["passed"] else "retained").inc()
            PROMOTION.labels("promote" if result["decision"]["action"] == "promote" else "rollback").inc()
            audit("promotion_decision", {
                "job_id": job_id,
                "action": result["decision"]["action"],
                "champion_version": result["decision"]["champion_version"],
                "challenger_version": result["decision"]["challenger_version"],
            })
            s.reload()
        except Exception as exc:
            s.jobs[job_id].update({"status": "failed", "error": str(exc)})
            RETRAIN.labels("failed").inc()

    threading.Thread(target=worker, daemon=True).start()
    return {"accepted": True, "job_id": job_id, "status_url": f"/demo/job/{job_id}"}


@app.post("/demo/retrain", dependencies=[Depends(require_api_key)])
def trigger_retraining(payload: dict = None):
    return start_retraining((payload or {}).get("shift_type"))


@app.get("/demo/job/{job_id}")
def job_status(job_id: str):
    job = state().jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown job")
    resp = dict(job)
    resp["active_version"] = state().version
    log_path = job.get("log")
    if log_path and os.path.exists(log_path):
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                lines = f.read().splitlines()
            resp["log_tail"] = "\n".join(lines[-12:])
        except OSError:
            resp["log_tail"] = ""
    return resp


@app.post("/reload", dependencies=[Depends(require_api_key)])
def reload_model():
    previous = state().version
    state().reload()
    audit("model_reload", {"previous_version": previous, "new_version": state().version})
    return {"status": "reloaded", "version": state().version}


@app.post("/rollback", dependencies=[Depends(require_api_key)])
def rollback():
    target = state().registry.rollback()
    ROLLBACK.inc()
    state().reload()
    audit("rollback", {"restored_version": target, "active_version": state().version})
    return {"status": "rolled_back", "version": target, "active_version": state().version}
