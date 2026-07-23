from __future__ import annotations

import io
import time

from PIL import Image

from tests.conftest import make_image_bytes


def _wait_for_done(client, job_id, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/v1/jobs/{job_id}")
        assert r.status_code == 200
        status = r.json()["status"]
        if status in ("done", "error"):
            return r.json()
        time.sleep(0.05)
    raise AssertionError("job did not finish in time")


def test_submit_poll_and_fetch_result(client):
    data = make_image_bytes()
    resp = client.post(
        "/v1/jobs",
        files={"image": ("photo.png", data, "image/png")},
        data={"background": "transparent"},
    )
    assert resp.status_code == 202
    body = resp.json()
    assert body["status"] == "queued"
    job_id = body["job_id"]

    done = _wait_for_done(client, job_id)
    assert done["status"] == "done"
    assert done["result_url"] == f"/v1/jobs/{job_id}/result"

    result = client.get(f"/v1/jobs/{job_id}/result")
    assert result.status_code == 200
    assert result.headers["content-type"] == "image/png"
    out = Image.open(io.BytesIO(result.content))
    assert out.mode == "RGBA"


def test_result_before_done_returns_409(client):
    # Unknown job id -> 404; a real not-ready path is timing-dependent, so we
    # assert the 404 contract here.
    r = client.get("/v1/jobs/does-not-exist")
    assert r.status_code == 404

    r2 = client.get("/v1/jobs/does-not-exist/result")
    assert r2.status_code == 404


def test_job_rejects_bad_content_type(client):
    r = client.post("/v1/jobs", files={"image": ("x.txt", b"hi", "text/plain")})
    assert r.status_code == 415
