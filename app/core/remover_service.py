"""Orchestrates a background-removal request end to end.

Owns the loaded backend and the concurrency guard. Inference is CPU/GPU-bound and
blocking, so it runs in a bounded thread pool with a timeout; the semaphore caps
simultaneous inferences to protect the device from thrashing under load.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from PIL import Image

from app.config import Settings
from app.core.backends.base import BackgroundRemover
from app.core.errors import BackendNotReadyError, InferenceTimeoutError
from app.core import cache as cache_mod
from app.core import image_ops
from app.core.metrics import Metrics

log = logging.getLogger(__name__)

Background = Literal["transparent", "white", "black"]


class RemoverService:
    def __init__(
        self,
        backend: BackgroundRemover,
        settings: Settings,
        *,
        cache: "cache_mod.ResultCache | None" = None,
        metrics: "Metrics | None" = None,
    ) -> None:
        self._backend = backend
        self._settings = settings
        # Explicit None check: an empty InMemoryLRUCache is falsy (it defines
        # __len__), so `cache or NullCache()` would wrongly discard it.
        self._cache = cache if cache is not None else cache_mod.NullCache()
        self._metrics = metrics
        self._semaphore = asyncio.Semaphore(settings.max_concurrent_inferences)
        self._executor = ThreadPoolExecutor(
            max_workers=settings.max_concurrent_inferences,
            thread_name_prefix="infer",
        )

    @property
    def backend_name(self) -> str:
        return self._backend.name

    @property
    def is_ready(self) -> bool:
        return self._backend.is_ready

    def load(self) -> None:
        self._backend.load()

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    async def remove_background(
        self,
        data: bytes,
        *,
        background: Background = "transparent",
        output_format: image_ops.OutputFormat = "png",
    ) -> tuple[bytes, dict]:
        """Return (encoded_image_bytes, metadata)."""
        if not self._backend.is_ready:
            raise BackendNotReadyError("Model backend is still loading")

        # Content-hash cache: identical bytes + options skip the model entirely.
        key = cache_mod.make_key(
            data, background=background, output_format=output_format
        )
        hit = self._cache.get(key)
        if self._metrics:
            self._metrics.count_cache(hit is not None)
        if hit is not None:
            return hit.data, {**hit.meta, "cache": "hit"}

        image = image_ops.decode_image(data, self._settings.max_megapixels)
        started = time.perf_counter()

        async with self._semaphore:
            alpha = await self._run_inference(image)

        infer_ms = (time.perf_counter() - started) * 1000
        result = image_ops.compose_cutout(image, alpha, background=background)
        encoded = image_ops.encode_image(result, output_format)
        total_ms = (time.perf_counter() - started) * 1000

        if self._metrics:
            self._metrics.observe_inference(self._backend.name, infer_ms / 1000)

        meta = {
            "backend": self._backend.name,
            "width": image.width,
            "height": image.height,
            "inference_ms": round(infer_ms, 1),
            "output_format": output_format,
            "background": background,
            "cache": "miss",
        }
        self._cache.put(
            key,
            cache_mod.CachedResult(
                data=encoded,
                media_type=image_ops.media_type_for(output_format),
                meta={k: v for k, v in meta.items() if k != "cache"},
            ),
        )
        log.info(
            "processed %dx%d in %.0f ms (inference %.0f ms) via %s",
            image.width, image.height, total_ms, infer_ms, self._backend.name,
            extra={
                "event": "processed",
                "backend": self._backend.name,
                "width": image.width,
                "height": image.height,
                "inference_ms": round(infer_ms, 1),
                "total_ms": round(total_ms, 1),
                "output_bytes": len(encoded),
            },
        )
        return encoded, meta

    async def _run_inference(self, image: Image.Image) -> Image.Image:
        loop = asyncio.get_running_loop()
        fn = functools.partial(self._backend.infer_alpha, image)
        try:
            return await asyncio.wait_for(
                loop.run_in_executor(self._executor, fn),
                timeout=self._settings.inference_timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            raise InferenceTimeoutError("Inference exceeded time limit") from exc
