"""Dependency-free backend for CI/tests and local smoke-testing.

Produces a deterministic, plausible alpha matte (a centered ellipse) so the
whole HTTP + image pipeline can be exercised without downloading any model
weights. NOT a real segmentation model — never enable in production.
"""

from __future__ import annotations

from PIL import Image, ImageDraw


class StubRemover:
    name = "stub"

    def __init__(self) -> None:
        self._loaded = False

    def load(self) -> None:
        self._loaded = True

    @property
    def is_ready(self) -> bool:
        return self._loaded

    def infer_alpha(self, image: Image.Image) -> Image.Image:
        w, h = image.size
        mask = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(mask)
        # Centered ellipse covering ~70% of the frame as a fake "subject".
        margin_x, margin_y = int(w * 0.15), int(h * 0.15)
        draw.ellipse(
            (margin_x, margin_y, w - margin_x, h - margin_y),
            fill=255,
        )
        return mask
