"""Pluggable inference-backend contract.

Every engine (BiRefNet, rembg, stub, a future BRIA licensed model, ...) implements
`BackgroundRemover`. The rest of the service depends only on this interface, so
swapping the SOTA model is a one-class change with no API impact.
"""

from __future__ import annotations

import abc

from PIL import Image


class BackgroundRemover(abc.ABC):
    """Estimates a foreground alpha matte for an image.

    Implementations must be safe to call from a worker thread (the service runs
    the blocking `infer_alpha` call in a thread pool).
    """

    #: Human-readable backend id, surfaced in /health and logs.
    name: str = "base"

    @abc.abstractmethod
    def load(self) -> None:
        """Load weights / warm the model. Called once at startup.

        Must be idempotent and may be slow (downloads, GPU allocation).
        """

    @abc.abstractmethod
    def infer_alpha(self, image: Image.Image) -> Image.Image:
        """Return a single-channel ("L") alpha matte matching `image`'s size.

        `image` is RGB. 255 = fully foreground, 0 = fully background.
        """

    @property
    def is_ready(self) -> bool:
        return True
