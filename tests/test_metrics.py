from __future__ import annotations

from tests.conftest import make_image_bytes


def test_metrics_endpoint_exposes_prometheus(client):
    # Generate some activity first.
    data = make_image_bytes()
    client.post("/v1/remove-background", files={"image": ("p.png", data, "image/png")})

    resp = client.get("/metrics")
    assert resp.status_code == 200
    body = resp.text
    # Core instruments should be present.
    assert "bgremove_requests_total" in body
    assert "bgremove_inference_seconds" in body
    assert "bgremove_cache_hits_total" in body or "bgremove_cache_misses_total" in body


def test_error_paths_counted(client):
    # Trigger a 415 so the error counter increments; endpoint should still serve.
    client.post("/v1/remove-background", files={"image": ("x.txt", b"hi", "text/plain")})
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "bgremove_errors_total" in resp.text
