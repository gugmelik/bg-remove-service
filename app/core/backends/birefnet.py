"""BiRefNet backend — the production SOTA engine (MIT).

Bilateral Reference for High-Resolution Dichotomous Image Segmentation
(ZhengPeng7/BiRefNet). Best-in-class fine-structure (hair/fur) recovery among
commercially-usable models. Requires the `birefnet` extra (torch, torchvision,
transformers) and benefits greatly from a GPU.

Reference inference recipe: resize to a square input, ImageNet-normalize, take
the model's final sigmoid map as the alpha matte, resize back to the original.
"""

from __future__ import annotations

import logging

from PIL import Image

log = logging.getLogger(__name__)

# ImageNet normalization used by BiRefNet.
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


class BiRefNetRemover:
    name = "birefnet"

    def __init__(
        self,
        model_id: str = "ZhengPeng7/BiRefNet",
        input_size: int = 1024,
        device: str = "auto",
    ) -> None:
        self._model_id = model_id
        self._input_size = input_size
        self._device_pref = device
        self._model = None
        self._device = None
        self._transform = None

    def _resolve_device(self) -> str:
        import torch  # type: ignore

        if self._device_pref != "auto":
            return self._device_pref
        return "cuda" if torch.cuda.is_available() else "cpu"

    def load(self) -> None:
        import torch  # type: ignore
        from torchvision import transforms  # type: ignore
        from transformers import AutoModelForImageSegmentation  # type: ignore

        self._device = self._resolve_device()
        log.info(
            "Loading BiRefNet",
            extra={"model_id": self._model_id, "device": self._device},
        )
        model = AutoModelForImageSegmentation.from_pretrained(
            self._model_id, trust_remote_code=True
        )
        # Half precision on GPU for speed/memory; full precision on CPU.
        if self._device == "cuda":
            model = model.half()
            torch.set_float32_matmul_precision("high")
        model.to(self._device)
        model.eval()
        self._model = model

        self._transform = transforms.Compose(
            [
                transforms.Resize((self._input_size, self._input_size)),
                transforms.ToTensor(),
                transforms.Normalize(_MEAN, _STD),
            ]
        )

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    def infer_alpha(self, image: Image.Image) -> Image.Image:
        import torch  # type: ignore

        if self._model is None:
            raise RuntimeError("BiRefNet backend not loaded")

        tensor = self._transform(image).unsqueeze(0).to(self._device)
        if self._device == "cuda":
            tensor = tensor.half()

        with torch.no_grad():
            preds = self._model(tensor)[-1].sigmoid().cpu()

        pred = preds[0].squeeze()  # (H, W) in [0, 1]
        mask = Image.fromarray((pred.float().numpy() * 255).astype("uint8"), mode="L")
        # Resize the matte back to the original image resolution.
        return mask.resize(image.size, Image.Resampling.BILINEAR)
