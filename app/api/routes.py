"""HTTP routes."""

from __future__ import annotations

import asyncio
import logging
from typing import Literal

from fastapi import APIRouter, File, Form, Request, Response, UploadFile
from fastapi.responses import JSONResponse

from app import __version__
from app.config import get_settings
from app.core.errors import (
    BackgroundRemovalError,
    InvalidImageError,
    PayloadTooLargeError,
    QueueFullError,
    UnsupportedMediaTypeError,
)
from app.core import fetch, image_ops, metrics as metrics_mod
from app.schemas import HealthResponse

log = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["ops"])
async def health(request: Request) -> HealthResponse:
    """Liveness + readiness. Returns 200 with ready=false until weights load."""
    service = request.app.state.service
    return HealthResponse(
        status="ok",
        backend=service.backend_name,
        ready=service.is_ready,
        version=__version__,
    )


@router.post(
    "/v1/remove-background",
    tags=["inference"],
    responses={
        200: {"content": {"image/png": {}}, "description": "Cutout image"},
        413: {"description": "Payload too large"},
        415: {"description": "Unsupported media type"},
        422: {"description": "Invalid or too-large image"},
        503: {"description": "Backend not ready"},
        504: {"description": "Inference timeout"},
    },
)
async def remove_background(
    request: Request,
    image: UploadFile | None = File(None, description="Photo to process"),
    image_url: str | None = Form(None, description="URL of a photo to fetch"),
    background: Literal["transparent", "white", "black"] = Form("transparent"),
    output_format: Literal["png", "webp"] = Form("png"),
) -> Response:
    """Remove the background from a photo (uploaded file **or** `image_url`).

    Returns the cutout as an image (PNG by default). Processing metadata is
    returned in `X-*` response headers.
    """
    settings = get_settings()
    data = await _resolve_input(image, image_url, settings)

    service = request.app.state.service
    encoded, meta = await service.remove_background(
        data, background=background, output_format=output_format
    )

    headers = {
        "X-Backend": str(meta["backend"]),
        "X-Inference-Ms": str(meta["inference_ms"]),
        "X-Image-Width": str(meta["width"]),
        "X-Image-Height": str(meta["height"]),
        "X-Cache": str(meta.get("cache", "miss")),
        "Cache-Control": "no-store",
    }
    return Response(
        content=encoded,
        media_type=image_ops.media_type_for(output_format),
        headers=headers,
    )


# --------------------------------------------------------------------------- #
# Async job queue (submit-and-poll)
# --------------------------------------------------------------------------- #


@router.post("/v1/jobs", tags=["jobs"], status_code=202)
async def submit_job(
    request: Request,
    image: UploadFile | None = File(None),
    image_url: str | None = Form(None),
    background: Literal["transparent", "white", "black"] = Form("transparent"),
    output_format: Literal["png", "webp"] = Form("png"),
) -> JSONResponse:
    """Enqueue a background-removal job (file **or** `image_url`); returns a job id.

    Use this for bursty or large workloads: the input is accepted immediately
    and processed by a worker pool, keeping the API responsive under load.
    """
    settings = get_settings()
    job_manager = request.app.state.job_manager
    if job_manager is None:
        raise BackgroundRemovalError("Job queue is disabled")

    data = await _resolve_input(image, image_url, settings)

    try:
        job = await job_manager.submit(
            data, background=background, output_format=output_format
        )
    except asyncio.QueueFull:
        raise QueueFullError("Job queue is full; retry shortly") from None

    return JSONResponse(status_code=202, content=job.public_dict())


@router.get("/v1/jobs/{job_id}", tags=["jobs"])
async def get_job(request: Request, job_id: str) -> JSONResponse:
    """Poll a job's status. When `status` is `done`, fetch `result_url`."""
    job_manager = request.app.state.job_manager
    job = job_manager.get(job_id) if job_manager else None
    if job is None:
        return JSONResponse(status_code=404, content={"error": "job not found", "code": "not_found"})
    return JSONResponse(content=job.public_dict())


@router.get("/v1/jobs/{job_id}/result", tags=["jobs"])
async def get_job_result(request: Request, job_id: str) -> Response:
    """Download a finished job's cutout image."""
    job_manager = request.app.state.job_manager
    job = job_manager.get(job_id) if job_manager else None
    if job is None:
        return JSONResponse(status_code=404, content={"error": "job not found", "code": "not_found"})
    if job.status.value == "error":
        return JSONResponse(status_code=422, content={"error": job.error, "code": job.error_code})
    if job.status.value != "done":
        # Not ready yet — tell the client to keep polling.
        return JSONResponse(
            status_code=409,
            content={"error": "job not finished", "code": "not_ready", "status": job.status.value},
            headers={"Retry-After": "1"},
        )
    return Response(
        content=job.result,
        media_type=job.media_type,
        headers={"X-Cache": str(job.meta.get("cache", "miss")), "Cache-Control": "no-store"},
    )


# --------------------------------------------------------------------------- #
# Observability
# --------------------------------------------------------------------------- #


@router.get("/metrics", tags=["ops"])
async def metrics_endpoint(request: Request) -> Response:
    """Prometheus exposition. 404 if metrics are disabled / lib not installed."""
    metrics = getattr(request.app.state, "metrics", None)
    payload = metrics.render() if metrics is not None else None
    if payload is None:
        return JSONResponse(status_code=404, content={"error": "metrics disabled", "code": "not_found"})
    return Response(content=payload, media_type=metrics_mod.CONTENT_TYPE)


async def _resolve_input(image, image_url, settings) -> bytes:
    """Return image bytes from exactly one of an upload or an image_url.

    Applies content-type checks (upload) and SSRF-guarded fetching (URL) before
    any bytes reach the model.
    """
    has_file = image is not None and getattr(image, "filename", None)
    has_url = bool(image_url and image_url.strip())
    if has_file and has_url:
        raise InvalidImageError("Provide only one of 'image' (file) or 'image_url'")
    if not has_file and not has_url:
        raise InvalidImageError("Provide an 'image' file or an 'image_url'")

    if has_url:
        if not settings.allow_url_input:
            raise InvalidImageError("URL input is disabled on this service")
        # Blocking network I/O -> run off the event loop.
        return await asyncio.to_thread(
            fetch.fetch_url_bytes,
            image_url.strip(),
            max_bytes=settings.max_upload_bytes,
            timeout=settings.url_fetch_timeout_seconds,
            block_private=settings.block_private_network,
        )

    if image.content_type not in settings.allowed_content_types:
        raise UnsupportedMediaTypeError(
            f"Content-Type {image.content_type!r} not allowed. "
            f"Allowed: {', '.join(settings.allowed_content_types)}"
        )
    return await _read_capped(image, settings.max_upload_bytes)


async def _read_capped(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload, aborting early if it exceeds the byte cap."""
    chunks: list[bytes] = []
    total = 0
    while chunk := await upload.read(1 << 20):  # 1 MiB
        total += len(chunk)
        if total > max_bytes:
            raise PayloadTooLargeError(
                f"Upload exceeds {max_bytes} bytes"
            )
        chunks.append(chunk)
    return b"".join(chunks)
