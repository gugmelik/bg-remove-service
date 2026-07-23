from __future__ import annotations

import io
import os

import pytest
from PIL import Image

# Force the dependency-free backend before the app imports settings.
os.environ.setdefault("BGR_BACKEND", "stub")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import create_app  # noqa: E402


@pytest.fixture(scope="session")
def client():
    app = create_app()
    with TestClient(app) as c:  # triggers lifespan (model load)
        yield c


def make_image_bytes(
    size=(256, 256), color=(120, 40, 200), fmt="PNG"
) -> bytes:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()
