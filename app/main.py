"""FastAPI application entrypoint.

Loads the configured model backend once at startup, wires routes, and maps
domain errors to clean JSON responses.
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api.routes import router
from app.config import get_settings
from app.core.backends.factory import build_backend
from app.core.errors import BackgroundRemovalError
from app.core.cache import InMemoryLRUCache, NullCache
from app.core.jobs import JobManager
from app.core.metrics import Metrics
from app.core.remover_service import RemoverService
from app.logging_config import configure_logging

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    log.info(
        "Starting %s", settings.app_name,
        extra={"backend": settings.backend, "env": settings.environment},
    )

    metrics = Metrics(enabled=settings.metrics_enabled)
    cache = (
        InMemoryLRUCache(settings.cache_max_entries)
        if settings.cache_enabled
        else NullCache()
    )
    backend = build_backend(settings)
    service = RemoverService(backend, settings, cache=cache, metrics=metrics)
    app.state.service = service
    app.state.settings = settings
    app.state.metrics = metrics

    # Warm the model so the first request isn't slow (and readiness flips true).
    try:
        service.load()
        log.info("Backend ready", extra={"backend": backend.name})
    except Exception:  # noqa: BLE001 - keep serving /health for diagnosis
        log.exception("Backend failed to load; /health will report not-ready")

    # Async job queue (submit-and-poll). Workers share the RemoverService.
    job_manager = None
    if settings.job_queue_enabled:
        job_manager = JobManager(
            service,
            workers=settings.job_workers or settings.max_concurrent_inferences,
            queue_maxsize=settings.job_queue_maxsize,
            ttl_seconds=settings.job_ttl_seconds,
            metrics=metrics,
        )
        await job_manager.start()
    app.state.job_manager = job_manager

    try:
        yield
    finally:
        if job_manager is not None:
            await job_manager.stop()
        service.shutdown()
        log.info("Shutdown complete")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Background Removal Service",
        version=__version__,
        description="Remove backgrounds from photos. SOTA-open engine: BiRefNet (MIT).",
        lifespan=lifespan,
    )

    # CORS is permissive here for the demo; lock down origins in production.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def observe_request(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id

        metrics = getattr(request.app.state, "metrics", None)
        if metrics is not None:
            # Use the matched route template (not the raw path) to keep label
            # cardinality bounded — /v1/jobs/{job_id} not /v1/jobs/<uuid>.
            route = request.scope.get("route")
            path = getattr(route, "path", request.url.path)
            metrics.observe_request(path, time.perf_counter() - start)
            metrics.count_request(request.method, path, response.status_code)
        return response

    @app.exception_handler(BackgroundRemovalError)
    async def handle_domain_error(request: Request, exc: BackgroundRemovalError):
        if exc.status_code >= 500:
            log.exception("Domain error", extra={"code": exc.code})
        else:
            log.warning("Client error: %s", exc, extra={"code": exc.code})
        metrics = getattr(request.app.state, "metrics", None)
        if metrics is not None:
            metrics.count_error(exc.code)
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": str(exc), "code": exc.code},
        )

    app.include_router(router)
    return app


app = create_app()
