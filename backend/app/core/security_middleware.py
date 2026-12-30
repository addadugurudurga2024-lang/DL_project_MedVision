"""
MedVision AI — M3 Rate Limiting, Security Headers & Non-PHI Observability Middleware
Location: backend/app/core/security_middleware.py
"""

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import re
import threading
import time
from typing import Deque, Dict, Optional, Tuple
import uuid

from fastapi import Request, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from backend.app.core.config import Settings
from backend.app.core.logging_config import get_logger

logger = get_logger("security.middleware")

_VALID_REQ_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


@dataclass
class ObservabilityMetrics:
    """Thread-safe aggregate operational metrics store (strictly non-PHI)."""

    started_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    total_requests: int = 0
    status_2xx: int = 0
    status_4xx: int = 0
    status_5xx: int = 0
    rate_limited_requests: int = 0
    auth_failures: int = 0
    inference_requests: int = 0
    explain_requests: int = 0
    inference_latency_sum_ms: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record_request(self, path: str, status_code: int, duration_ms: float) -> None:
        with self._lock:
            self.total_requests += 1
            if 200 <= status_code < 300:
                self.status_2xx += 1
            elif 400 <= status_code < 500:
                self.status_4xx += 1
            elif status_code >= 500:
                self.status_5xx += 1

            if status_code == status.HTTP_429_TOO_MANY_REQUESTS:
                self.rate_limited_requests += 1
            elif status_code == status.HTTP_401_UNAUTHORIZED:
                self.auth_failures += 1

            if path == "/api/v1/analyze":
                self.inference_requests += 1
                self.inference_latency_sum_ms += max(0.0, duration_ms)
            elif path == "/api/v1/explain":
                self.explain_requests += 1

    def snapshot(self) -> Dict[str, object]:
        with self._lock:
            avg_inf = (
                round(self.inference_latency_sum_ms / self.inference_requests, 2)
                if self.inference_requests > 0
                else 0.0
            )
            return {
                "started_at_utc": self.started_at_utc,
                "total_requests": self.total_requests,
                "status_2xx": self.status_2xx,
                "status_4xx": self.status_4xx,
                "status_5xx": self.status_5xx,
                "rate_limited_requests": self.rate_limited_requests,
                "auth_failures": self.auth_failures,
                "inference_requests": self.inference_requests,
                "explain_requests": self.explain_requests,
                "avg_analyze_roundtrip_ms": avg_inf,
            }


class SlidingWindowRateLimiter:
    """In-memory per-client IP sliding-window rate limiter with bounded key growth."""

    def __init__(self, settings: Settings, max_tracked_keys: int = 5000):
        self._settings = settings
        self._max_tracked_keys = max_tracked_keys
        self._lock = threading.Lock()
        self._buckets: Dict[str, Deque[float]] = {}

    def _classify_route(self, path: str) -> Optional[Tuple[str, int]]:
        if path in ("/", "/health", "/health/ready", "/docs", "/openapi.json", "/redoc"):
            return None
        if path in ("/api/v1/analyze", "/api/v1/explain"):
            return "inference", int(self._settings.rate_limit_inference_per_minute)
        if path in ("/api/v1/auth/login", "/api/v1/auth/register"):
            return "auth", int(self._settings.rate_limit_auth_per_minute)
        if path.startswith("/api/"):
            return "default", int(self._settings.rate_limit_default_per_minute)
        return None

    def check_and_consume(self, client_key: str, path: str) -> Tuple[bool, int, int, int]:
        """
        Return (allowed, limit, remaining, retry_after_seconds).
        """
        if not self._settings.rate_limit_enabled:
            return True, 0, 0, 0

        classified = self._classify_route(path)
        if classified is None:
            return True, 0, 0, 0

        bucket_name, limit = classified
        key = f"{bucket_name}:{client_key}"
        now = time.monotonic()
        cutoff = now - 60.0

        with self._lock:
            if len(self._buckets) >= self._max_tracked_keys and key not in self._buckets:
                # Evict oldest idle buckets safely
                stale = [k for k, dq in self._buckets.items() if not dq or dq[-1] < cutoff]
                for sk in stale[: max(1, len(stale))]:
                    del self._buckets[sk]
                if len(self._buckets) >= self._max_tracked_keys:
                    oldest_key = next(iter(self._buckets))
                    del self._buckets[oldest_key]

            dq = self._buckets.get(key)
            if dq is None:
                dq = deque()
                self._buckets[key] = dq

            while dq and dq[0] <= cutoff:
                dq.popleft()

            if len(dq) >= limit:
                retry_after = max(1, int(60.0 - (now - dq[0])) + 1)
                return False, limit, 0, retry_after

            dq.append(now)
            remaining = max(0, limit - len(dq))
            return True, limit, remaining, 0


def _resolve_client_ip(request: Request, trust_proxy_headers: bool) -> str:
    if trust_proxy_headers:
        # Prefer proxy-overwritten X-Real-IP ($remote_addr in Nginx) to block client XFF spoofing
        real_ip = request.headers.get("x-real-ip", "").strip()
        if real_ip:
            return real_ip[:64]
        fwd = request.headers.get("x-forwarded-for", "").strip()
        if fwd:
            # Proxy appends socket peer on the right ($proxy_add_x_forwarded_for); never trust leftmost spoofed hop
            return fwd.split(",")[-1].strip()[:64] or "unknown"
    if request.client and request.client.host:
        return str(request.client.host)[:64]
    return "local"


class SecurityHeadersAndObservabilityMiddleware(BaseHTTPMiddleware):
    """Applies rate limiting, X-Request-ID correlation, OWASP security headers, and non-PHI counters."""

    def __init__(self, app, *, settings: Settings, rate_limiter: SlidingWindowRateLimiter, metrics: ObservabilityMetrics):
        super().__init__(app)
        self._settings = settings
        self._limiter = rate_limiter
        self._metrics = metrics

    async def dispatch(self, request: Request, call_next):
        req_id_raw = request.headers.get("x-request-id", "").strip()
        req_id = req_id_raw if _VALID_REQ_ID_RE.match(req_id_raw) else f"req_{uuid.uuid4().hex[:12]}"
        t0 = time.perf_counter()

        path = request.url.path
        rate_headers: Dict[str, str] = {}
        if request.method != "OPTIONS":
            client_ip = _resolve_client_ip(request, self._settings.trust_proxy_headers)
            allowed, limit, remaining, retry_after = self._limiter.check_and_consume(client_ip, path)
            if limit > 0:
                rate_headers["X-RateLimit-Limit"] = str(limit)
                rate_headers["X-RateLimit-Remaining"] = str(remaining)
            if not allowed:
                dur_ms = (time.perf_counter() - t0) * 1000.0
                self._metrics.record_request(path, status.HTTP_429_TOO_MANY_REQUESTS, dur_ms)
                resp = JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={
                        "status": "error",
                        "error_code": "RATE_LIMIT_EXCEEDED",
                        "message": "Too many requests. Please wait briefly before retrying.",
                        "details": {"retry_after_seconds": retry_after},
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    },
                )
                resp.headers["Retry-After"] = str(retry_after)
                for k, v in rate_headers.items():
                    resp.headers[k] = v
                self._apply_security_headers(resp, path, req_id)
                return resp

        response = await call_next(request)
        dur_ms = (time.perf_counter() - t0) * 1000.0
        self._metrics.record_request(path, response.status_code, dur_ms)
        for k, v in rate_headers.items():
            response.headers[k] = v
        self._apply_security_headers(response, path, req_id)
        return response

    def _apply_security_headers(self, response, path: str, req_id: str) -> None:
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["X-XSS-Protection"] = "0"
        if path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        if self._settings.enable_hsts:
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
