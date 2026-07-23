"""Image decoding, validation, and output composition.

Keeps all Pillow-specific and security-sensitive handling in one place.
"""

from __future__ import annotations

import io
from typing import Literal

from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.errors import ImageTooLargeError, InvalidImageError

OutputFormat = Literal["png", "webp"]

# Refuse to decode absurdly large images (decompression-bomb guard). Pillow's
# own limit raises DecompressionBombError; we also enforce our own megapixel cap.
Image.MAX_IMAGE_PIXELS = 178_956_970  # ~178 MP, Pillow default-ish hard ceiling


def decode_image(data: bytes, max_megapixels: float) -> Image.Image:
    """Decode bytes to an RGB image, applying EXIF orientation.

    Raises InvalidImageError / ImageTooLargeError on bad or oversized input.
    """
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InvalidImageError(f"Could not decode image: {exc}") from exc

    megapixels = (img.width * img.height) / 1_000_000
    if megapixels > max_megapixels:
        raise ImageTooLargeError(
            f"Image is {megapixels:.1f} MP; limit is {max_megapixels:.0f} MP"
        )

    # Honor EXIF orientation, then drop metadata by converting to RGB.
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def compose_cutout(
    original: Image.Image,
    alpha: Image.Image,
    background: Literal["transparent", "white", "black"] = "transparent",
) -> Image.Image:
    """Attach `alpha` to `original` and optionally flatten onto a solid color."""
    if alpha.size != original.size:
        alpha = alpha.resize(original.size, Image.Resampling.BILINEAR)

    rgba = original.convert("RGBA")
    rgba.putalpha(alpha)

    if background == "transparent":
        return rgba
    fill = (255, 255, 255, 255) if background == "white" else (0, 0, 0, 255)
    flat = Image.new("RGBA", rgba.size, fill)
    flat.alpha_composite(rgba)
    return flat.convert("RGB")


def encode_image(image: Image.Image, fmt: OutputFormat) -> bytes:
    buf = io.BytesIO()
    if fmt == "png":
        image.save(buf, format="PNG", optimize=True)
    elif fmt == "webp":
        image.save(buf, format="WEBP", lossless=True)
    else:  # pragma: no cover - guarded by API validation
        raise InvalidImageError(f"Unsupported output format: {fmt}")
    return buf.getvalue()


def media_type_for(fmt: OutputFormat) -> str:
    return "image/png" if fmt == "png" else "image/webp"
