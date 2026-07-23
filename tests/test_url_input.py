from __future__ import annotations

import io
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from PIL import Image

from app.core.errors import InvalidImageError, PayloadTooLargeError
from app.core.fetch import fetch_url_bytes


def _png_bytes(size=(48, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (200, 100, 50)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def image_server():
    payload = _png_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *a):  # silence
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    host, port = server.server_address
    try:
        yield f"http://127.0.0.1:{port}/image.png", payload
    finally:
        server.shutdown()


# --- SSRF / validation guards (no network needed) ---

def test_rejects_non_http_scheme():
    with pytest.raises(InvalidImageError):
        fetch_url_bytes("file:///etc/passwd", max_bytes=1000, timeout=5)


def test_blocks_loopback_by_default():
    # 127.0.0.1 is loopback -> blocked before any connection is made.
    with pytest.raises(InvalidImageError):
        fetch_url_bytes("http://127.0.0.1:1/x.png", max_bytes=1000, timeout=5)


def test_blocks_cloud_metadata_ip():
    with pytest.raises(InvalidImageError):
        fetch_url_bytes("http://169.254.169.254/latest/meta-data", max_bytes=1000, timeout=5)


# --- Happy path + size cap (real local server, guard disabled) ---

def test_fetches_image_when_allowed(image_server):
    url, payload = image_server
    data = fetch_url_bytes(url, max_bytes=1_000_000, timeout=5, block_private=False)
    assert data == payload


def test_enforces_size_cap(image_server):
    url, payload = image_server
    with pytest.raises(PayloadTooLargeError):
        fetch_url_bytes(url, max_bytes=len(payload) - 1, timeout=5, block_private=False)


# --- Endpoint-level validation ---

def test_endpoint_requires_an_input(client):
    r = client.post("/v1/remove-background", data={"background": "white"})
    assert r.status_code == 422
    assert r.json()["code"] == "invalid_image"


def test_endpoint_rejects_both_inputs(client):
    data = _png_bytes()
    r = client.post(
        "/v1/remove-background",
        files={"image": ("p.png", data, "image/png")},
        data={"image_url": "http://example.com/x.png"},
    )
    assert r.status_code == 422


def test_endpoint_ssrf_blocked(client):
    r = client.post(
        "/v1/remove-background",
        data={"image_url": "http://127.0.0.1:1/x.png"},
    )
    assert r.status_code == 422
    assert r.json()["code"] == "invalid_image"
