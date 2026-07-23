"""Backend selection. Maps the `BGR_BACKEND` setting to a concrete engine."""

from __future__ import annotations

from app.config import Settings
from app.core.backends.base import BackgroundRemover


def build_backend(settings: Settings) -> BackgroundRemover:
    name = settings.backend
    if name == "stub":
        from app.core.backends.stub import StubRemover

        return StubRemover()
    if name == "rembg":
        from app.core.backends.rembg_backend import RembgRemover

        return RembgRemover(model=settings.rembg_model)
    if name == "birefnet":
        from app.core.backends.birefnet import BiRefNetRemover

        return BiRefNetRemover(
            model_id=settings.birefnet_model_id,
            input_size=settings.birefnet_input_size,
            device=settings.device,
        )
    raise ValueError(f"Unknown backend: {name!r}")
