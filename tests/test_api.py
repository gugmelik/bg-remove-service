from __future__ import annotations

import io

from PIL import Image

from tests.conftest import make_image_bytes


def test_health_ready(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["backend"] == "stub"
    assert body["ready"] is True


def test_remove_background_returns_transparent_png(client):
    data = make_image_bytes()
    resp = client.post(
        "/v1/remove-background",
        files={"image": ("photo.png", data, "image/png")},
    )
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"] == "image/png"
    assert resp.headers["X-Backend"] == "stub"

    out = Image.open(io.BytesIO(resp.content))
    assert out.mode == "RGBA"
    # The stub matte is a centered ellipse: corners transparent, center opaque.
    assert out.getpixel((0, 0))[3] == 0
    assert out.getpixel((out.width // 2, out.height // 2))[3] == 255


def test_white_background_flattens_to_rgb(client):
    data = make_image_bytes()
    resp = client.post(
        "/v1/remove-background",
        files={"image": ("photo.png", data, "image/png")},
        data={"background": "white", "output_format": "png"},
    )
    assert resp.status_code == 200
    out = Image.open(io.BytesIO(resp.content))
    assert out.mode == "RGB"
    assert out.getpixel((0, 0)) == (255, 255, 255)


def test_rejects_unsupported_content_type(client):
    resp = client.post(
        "/v1/remove-background",
        files={"image": ("note.txt", b"hello", "text/plain")},
    )
    assert resp.status_code == 415
    assert resp.json()["code"] == "unsupported_media_type"


def test_rejects_corrupt_image(client):
    resp = client.post(
        "/v1/remove-background",
        files={"image": ("broken.png", b"not-a-real-image", "image/png")},
    )
    assert resp.status_code == 422
    assert resp.json()["code"] == "invalid_image"


def test_request_id_header_present(client):
    resp = client.get("/health")
    assert "X-Request-ID" in resp.headers
