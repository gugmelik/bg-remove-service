"""rembg backend — MIT, CPU-friendly. Default for local dev and a cheap tier.

Wraps the `rembg` library, which serves U²-Net / IS-Net / BiRefNet ONNX sessions.
We use it in "mask only" mode and do compositing ourselves so all backends share
one output path.
"""

from __future__ import annotations

import logging

from PIL import Image

log = logging.getLogger(__name__)


class RembgRemover:
    name = "rembg"

    def __init__(self, model: str = "isnet-general-use") -> None:
        self._model = model
        self._session = None

    def load(self) -> None:
        # Imported lazily so the package is only required when this backend is selected.
        from rembg import new_session  # type: ignore

        log.info("Loading rembg session", extra={"rembg_model": self._model})
        self._session = new_session(self._model)

    @property
    def is_ready(self) -> bool:
        return self._session is not None

    def infer_alpha(self, image: Image.Image) -> Image.Image:
        from rembg import remove  # type: ignore

        if self._session is None:
            raise RuntimeError("rembg backend not loaded")
        # `only_mask=True` returns a single-channel alpha matte.
        mask = remove(image, session=self._session, only_mask=True)
        if not isinstance(mask, Image.Image):  # rembg returns PIL for PIL input
            mask = Image.fromarray(mask)
        return mask.convert("L")
