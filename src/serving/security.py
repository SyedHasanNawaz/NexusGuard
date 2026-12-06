"""Security controls for the serving API: headers, rate limits, audit logging,
adversarial-input detection and static secret scanning."""
import hashlib
import json
import logging
import os
import re
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

from src.serving.common import load_config, read_json

logger = logging.getLogger("Security")

SECRET_PATTERNS = {
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    "hardcoded_api_key": re.compile(
        r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*[\"'][A-Za-z0-9_\-]{16,}[\"']"),
}
DANGEROUS_PATTERNS = {
    "unsafe_yaml_load": re.compile(r"yaml\.load\s*\("),
    "eval_exec": re.compile(r"(?<![\w.])(?:eval|exec)\s*\("),
    "pickle_from_request": re.compile(r"pickle\.loads?\s*\(\s*(?:request|payload|data|body)"),
}
SKIP_DIRS = {".git", ".venv", "__pycache__", "mlruns", "data", "reports", ".pytest_cache"}


class SecurityHeadersMiddleware:
    """Add defensive HTTP headers to every response."""

    def __init__(self, app, config: dict = None):
        self.app = app
        self.config = config or load_config()
        self.allowed = self.config.get("security", {}).get("allowed_origins", [])

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        origin = ""
        for key, value in scope.get("headers", []):
            if key == b"origin":
                origin = value.decode("latin-1")
                break
        allow = origin if origin in self.allowed else (self.allowed[0] if self.allowed else None)

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = dict(message.get("headers", []))
                headers.setdefault(b"x-content-type-options", b"nosniff")
                headers.setdefault(b"x-frame-options", b"DENY")
                headers.setdefault(b"referrer-policy", b"no-referrer")
                headers.setdefault(b"content-security-policy",
                                   b"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:")
                headers.setdefault(b"permissions-policy", b"camera=(), microphone=(), geolocation=()")
                headers.setdefault(b"strict-transport-security", b"max-age=31536000; includeSubDomains")
                if allow:
                    headers[b"access-control-allow-origin"] = allow.encode("latin-1")
                message["headers"] = [(k, v) for k, v in headers.items()]
            await send(message)

        return await self.app(scope, receive, send_with_headers)


class RateLimitMiddleware:
    """Simple per-client sliding-window limiter (no external dependency)."""

    def __init__(self, app, config: dict = None):
        self.app = app
        cfg = (config or load_config()).get("security", {})
        self.limit = int(cfg.get("rate_limit_per_minute", 120))
        self.window = float(cfg.get("rate_limit_window_seconds", 60))
        self.visits = defaultdict(deque)
        self.exempt_exact = {"/health", "/metrics", "/"}
        self.exempt_prefix = ("/static",)

    def _client(self, scope) -> str:
        for key, value in scope.get("headers", []):
            if key == b"x-forwarded-for":
                return value.decode("latin-1").split(",")[0].strip()
            if key == b"x-real-ip":
                return value.decode("latin-1")
        return (scope.get("client") or ("unknown", 0))[0]

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        if path in self.exempt_exact or path.startswith(self.exempt_prefix):
            return await self.app(scope, receive, send)

        client = self._client(scope)
        now = time.monotonic()
        hits = self.visits[client]
        while hits and hits[0] <= now - self.window:
            hits.popleft()
        if len(hits) >= self.limit:
            retry = max(1, int(self.window - (now - hits[0])) + 1)
            body = json.dumps({"detail": "Rate limit exceeded", "retry_after": retry}).encode()
            await send({
                "type": "http.response.start", "status": 429,
                "headers": [(b"content-type", b"application/json"),
                            (b"retry-after", str(retry).encode())],
            })
            await send({"type": "http.response.body", "body": body})
            return
        hits.append(now)
        return await self.app(scope, receive, send)


def audit(action: str, detail: dict, path: str = "reports/security_audit.log") -> dict:
    """Append a structured, append-only audit record for a security-relevant action."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "action": action,
        "detail": detail,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
    logger.info(f"security audit: {action}")
    return record


def api_key_fingerprint(key: str) -> str:
    """Never log the key itself — a short digest is enough to correlate events."""
    return hashlib.sha256((key or "").encode()).hexdigest()[:12]


def adversarial_suspicion(model, x: torch.Tensor, device=None) -> dict:
    """Flag inputs whose prediction is unstable under feature-squeezing.

    Benign digits stay confident and stable after 3x3 smoothing; adversarial
    examples typically lose confidence or flip class. This runs in no-grad mode
    and is cheap enough for every prediction.
    """
    device = device or x.device
    model.eval()
    with torch.no_grad():
        original = model(x.to(device))
        smoothed = model(F.avg_pool2d(x.to(device), kernel_size=3, stride=1, padding=1))
        p_orig = F.softmax(original, dim=1)
        p_smooth = F.softmax(smoothed, dim=1)
        c_orig = float(p_orig.max().item())
        c_smooth = float(p_smooth.max().item())
        flip = int(p_orig.argmax().item()) != int(p_smooth.argmax().item())
    # A confident prediction that collapses under smoothing is suspicious.
    # A genuinely hard sample (low original confidence) is only mildly unstable,
    # so scale it down to avoid flagging legitimate ambiguous inputs.
    drop = max(0.0, c_orig - c_smooth)
    raw = min(1.0, drop + (0.5 if flip else 0.0))
    # A prediction flip under smoothing is itself strong evidence of an
    # adversarial input, regardless of how confident either prediction is.
    score = raw if (flip or c_orig >= 0.8) else raw * 0.4
    score = round(score, 4)
    return {
        "suspicion_score": score,
        "original_confidence": round(c_orig, 4),
        "smoothed_confidence": round(c_smooth, 4),
        "prediction_flipped_under_smoothing": flip,
        "suspicious": bool(score >= 0.35),
    }


def scan_source(root: str = ".", config: dict = None) -> list:
    """Local, read-only scan for hardcoded secrets and dangerous code patterns."""
    findings = []
    patterns = {**SECRET_PATTERNS, **DANGEROUS_PATTERNS}
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in files:
            if not name.endswith((".py", ".yaml", ".yml", ".json", ".md", ".sh", ".env")):
                continue
            path = Path(base) / name
            try:
                text = path.read_text(errors="ignore")
            except OSError:
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                for label, pattern in patterns.items():
                    if pattern.search(line):
                        findings.append({
                            "type": label,
                            "file": str(path),
                            "line": lineno,
                            "evidence": line.strip()[:100],
                        })
    return findings
