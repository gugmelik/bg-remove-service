"""Prometheus metrics at the service boundary.

Degrades gracefully: if `prometheus_client` isn't installed (or metrics are
disabled), every helper here becomes a no-op and `/metrics` returns 404, so the
service still runs with the core dependencies only.

Autoscalers can key on `bgremove_queue_depth` / `bgremove_jobs_inflight`.
"""

from __future__ import annotations

from typing import Optional

try:  # optional dependency
    from prometheus_client import (
        CONTENT_TYPE_LATEST,
        Counter,
        Gauge,
        Histogram,
        generate_latest,
    )

    _AVAILABLE = True
except Exception:  # noqa: BLE001
    _AVAILABLE = False
    CONTENT_TYPE_LATEST = "text/plain"


class Metrics:
    """Holds the metric instruments. One instance lives on app.state."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled and _AVAILABLE
        if not self.enabled:
            return

        self.requests = Counter(
            "bgremove_requests_total",
            "HTTP requests processed",
            ["method", "path", "status"],
        )
        self.request_seconds = Histogram(
            "bgremove_request_seconds",
            "End-to-end HTTP request latency",
            ["path"],
        )
        self.inference_seconds = Histogram(
            "bgremove_inference_seconds",
            "Model inference latency",
            ["backend"],
            buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32),
        )
        self.errors = Counter(
            "bgremove_errors_total", "Background-removal errors", ["code"]
        )
        self.cache_hits = Counter("bgremove_cache_hits_total", "Result cache hits")
        self.cache_misses = Counter(
            "bgremove_cache_misses_total", "Result cache misses"
        )
        self.queue_depth = Gauge(
            "bgremove_queue_depth", "Jobs waiting in the queue"
        )
        self.jobs_inflight = Gauge(
            "bgremove_jobs_inflight", "Jobs currently being processed"
        )

    # --- Recording helpers (all no-ops when disabled) ---
    def observe_inference(self, backend: str, seconds: float) -> None:
        if self.enabled:
            self.inference_seconds.labels(backend=backend).observe(seconds)

    def observe_request(self, path: str, seconds: float) -> None:
        if self.enabled:
            self.request_seconds.labels(path=path).observe(seconds)

    def count_request(self, method: str, path: str, status: int) -> None:
        if self.enabled:
            self.requests.labels(method=method, path=path, status=str(status)).inc()

    def count_error(self, code: str) -> None:
        if self.enabled:
            self.errors.labels(code=code).inc()

    def count_cache(self, hit: bool) -> None:
        if not self.enabled:
            return
        (self.cache_hits if hit else self.cache_misses).inc()

    def set_queue_depth(self, depth: int) -> None:
        if self.enabled:
            self.queue_depth.set(depth)

    def set_jobs_inflight(self, n: int) -> None:
        if self.enabled:
            self.jobs_inflight.set(n)

    def render(self) -> Optional[bytes]:
        if not self.enabled:
            return None
        return generate_latest()


CONTENT_TYPE = CONTENT_TYPE_LATEST
