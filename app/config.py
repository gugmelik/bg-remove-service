"""Application configuration, loaded from environment variables.

All settings can be overridden via environment variables (or a `.env` file).
See `.env.example` for the full list with defaults.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BackendName = Literal["birefnet", "rembg", "stub"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="BGR_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Service ---
    app_name: str = "bg-remove-service"
    environment: Literal["dev", "staging", "prod"] = "dev"
    log_level: str = "INFO"
    # JSON logs in prod, human-readable in dev.
    log_json: bool = False

    # --- Model backend ---
    # Which inference engine to use.
    #   "birefnet" -> production SOTA (default; needs the `birefnet` extra + GPU)
    #   "rembg"    -> CPU-friendly MIT fallback (needs the `rembg` extra)
    #   "stub"     -> no ML deps, fake matte; used by CI/tests and quick smoke runs
    backend: BackendName = "birefnet"

    # BiRefNet-specific
    birefnet_model_id: str = "ZhengPeng7/BiRefNet"
    birefnet_input_size: int = 1024
    # "auto" -> cuda if available else cpu
    device: str = "auto"

    # rembg-specific
    rembg_model: str = "isnet-general-use"

    # --- Request limits (input hardening) ---
    max_upload_bytes: int = Field(default=15 * 1024 * 1024)  # 15 MiB
    max_megapixels: float = Field(default=40.0)  # decode-bomb guard
    allowed_content_types: tuple[str, ...] = (
        "image/jpeg",
        "image/png",
        "image/webp",
    )

    # --- URL input (fetch by link) ---
    # Accept an `image_url` instead of a file upload. Fetching user-supplied URLs
    # is an SSRF risk, so private/loopback/link-local targets are blocked by
    # default; disable the guard only in a trusted/internal deployment.
    allow_url_input: bool = True
    block_private_network: bool = True
    url_fetch_timeout_seconds: float = 15.0

    # Concurrency guard: max simultaneous inferences (protects a single
    # process's GPU/CPU from thrashing). The service runs blocking inference
    # in a bounded thread pool.
    max_concurrent_inferences: int = 2
    inference_timeout_seconds: float = 60.0

    # --- Result cache (content-hash) ---
    # Identical uploads (same bytes + options) return the cached cutout without
    # re-running the model. In-memory LRU by default; swap for Redis in prod.
    cache_enabled: bool = True
    cache_max_entries: int = 256

    # --- Async job queue ---
    # Submit-and-poll API for bursty/large workloads. In-process worker pool by
    # default (the JobStore/queue seam is where Redis + separate GPU workers slot
    # in). Number of workers defaults to max_concurrent_inferences when 0.
    job_queue_enabled: bool = True
    job_workers: int = 0
    job_queue_maxsize: int = 256
    job_ttl_seconds: int = 3600  # how long finished jobs (and results) are kept

    # --- Observability ---
    # Prometheus metrics at /metrics (request/inference latency, cache hits,
    # queue depth, errors). Autoscalers can key on bgremove_queue_depth.
    metrics_enabled: bool = True


@lru_cache
def get_settings() -> Settings:
    return Settings()
