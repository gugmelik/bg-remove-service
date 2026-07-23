from __future__ import annotations

import io

import pytest
from PIL import Image

from app.core.errors import ImageTooLargeError, InvalidImageError
from app.core import image_ops


def _png(size=(64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


def test_decode_valid_image():
    img = image_ops.decode_image(_png(), max_megapixels=40)
    assert img.mode == "RGB"
    assert img.size == (64, 64)


def test_decode_rejects_garbage():
    with pytest.raises(InvalidImageError):
        image_ops.decode_image(b"garbage", max_megapixels=40)


def test_decode_enforces_megapixel_cap():
    with pytest.raises(ImageTooLargeError):
        image_ops.decode_image(_png((2000, 2000)), max_megapixels=1)


def test_compose_transparent_uses_alpha():
    original = Image.new("RGB", (10, 10), (255, 0, 0))
    alpha = Image.new("L", (10, 10), 0)
    alpha.putpixel((5, 5), 255)
    out = image_ops.compose_cutout(original, alpha, background="transparent")
    assert out.mode == "RGBA"
    assert out.getpixel((0, 0))[3] == 0
    assert out.getpixel((5, 5))[3] == 255


def test_compose_resizes_mismatched_alpha():
    original = Image.new("RGB", (20, 20), (0, 255, 0))
    alpha = Image.new("L", (10, 10), 255)  # different size
    out = image_ops.compose_cutout(original, alpha)
    assert out.size == (20, 20)
