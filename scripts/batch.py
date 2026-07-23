#!/usr/bin/env python3
"""Batch background removal against a running bg-remove-service.

Sends every image in an input directory to the service and writes each cutout to
an output directory (same base name, `.png`). Requests run concurrently; the
server bounds actual inference via BGR_MAX_CONCURRENT_INFERENCES.

Usage:
    python scripts/batch.py <input_dir> [-o OUT_DIR] [options]

Examples:
    python scripts/batch.py /home/sepuhopar/dev/MODNet/boothImages
    python scripts/batch.py ./in -o ./out --background white -c 8

Options:
    -o, --out DIR        Output dir (default: <input_dir>_cutout)
    --url URL            Service base URL (default: http://localhost:8000)
    --background MODE    transparent | white | black (default: transparent)
    --format FMT         png | webp (default: png)
    -c, --concurrency N  Parallel in-flight requests (default: 8)
    --overwrite          Reprocess images even if an output already exists
    --timeout SEC        Per-request timeout (default: 120)

Dependency-free (uses only the Python standard library).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import mimetypes
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def encode_multipart(
    file_field: str, filename: str, filedata: bytes, content_type: str, fields: dict
) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    body = bytearray()
    for k, v in fields.items():
        body += (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'
        ).encode()
    body += (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode()
    body += filedata + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    return bytes(body), f"multipart/form-data; boundary={boundary}"


def process_one(path: Path, out_path: Path, args) -> tuple[Path, bool, str]:
    try:
        data = path.read_bytes()
        ctype = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        body, content_type = encode_multipart(
            "image",
            path.name,
            data,
            ctype,
            {"background": args.background, "output_format": args.format},
        )
        req = urllib.request.Request(
            f"{args.url}/v1/remove-background",
            data=body,
            method="POST",
            headers={"Content-Type": content_type},
        )
        with urllib.request.urlopen(req, timeout=args.timeout) as resp:
            out_path.write_bytes(resp.read())
            cache = resp.headers.get("X-Cache", "?")
            ms = resp.headers.get("X-Inference-Ms", "?")
        return path, True, f"{ms}ms cache={cache}"
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:200]
        return path, False, f"HTTP {e.code}: {detail}"
    except Exception as e:  # noqa: BLE001
        return path, False, f"{type(e).__name__}: {e}"


def submit_job(path: Path, args) -> str:
    """POST one image to the async queue; retry on 503 (queue full)."""
    data = path.read_bytes()
    ctype = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    body, content_type = encode_multipart(
        "image", path.name, data, ctype,
        {"background": args.background, "output_format": args.format},
    )
    backoff = 0.5
    for _ in range(12):
        req = urllib.request.Request(
            f"{args.url}/v1/jobs", data=body, method="POST",
            headers={"Content-Type": content_type},
        )
        try:
            with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                return json.loads(resp.read())["job_id"]
        except urllib.error.HTTPError as e:
            if e.code == 503:  # queue full — back off and retry
                time.sleep(backoff)
                backoff = min(backoff * 1.5, 5.0)
                continue
            raise
    raise RuntimeError("queue full: gave up after retries")


def poll_and_download(job_id: str, out_path: Path, args) -> tuple[bool, str]:
    """Poll a job to completion, then download its result."""
    deadline = time.time() + args.timeout
    while time.time() < deadline:
        with urllib.request.urlopen(f"{args.url}/v1/jobs/{job_id}", timeout=30) as r:
            st = json.loads(r.read())
        status = st["status"]
        if status == "done":
            with urllib.request.urlopen(
                f"{args.url}/v1/jobs/{job_id}/result", timeout=args.timeout
            ) as r:
                out_path.write_bytes(r.read())
                cache = r.headers.get("X-Cache", "?")
            ms = st.get("meta", {}).get("inference_ms", "?")
            return True, f"{ms}ms cache={cache}"
        if status == "error":
            return False, f"job error: {st.get('error')} ({st.get('code')})"
        time.sleep(args.poll_interval)
    return False, "timeout waiting for job"


def run_sync(todo, args) -> tuple[int, list]:
    ok = 0
    failed: list[tuple[Path, str]] = []
    with cf.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {ex.submit(process_one, f, o, args): f for f, o in todo}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            path, success, info = fut.result()
            (ok := ok + 1) if success else failed.append((path, info))
            print(f"[{i}/{len(todo)}] {'ok ' if success else 'FAIL'} {path.name}  {info}")
    return ok, failed


def run_async(todo, args) -> tuple[int, list]:
    """Two-phase: submit the whole burst to the queue, then poll + download."""
    failed: list[tuple[Path, str]] = []

    # Phase 1 — submit the burst. The server queue absorbs it; submits that hit a
    # full queue back off and retry (backpressure) while workers drain it.
    print(f"phase 1/2: submitting {len(todo)} jobs to the queue...")
    submitted: list[tuple[str, Path, Path]] = []  # (job_id, out_path, src)
    with cf.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {ex.submit(submit_job, f, args): (f, o) for f, o in todo}
        for fut in cf.as_completed(futs):
            f, o = futs[fut]
            try:
                submitted.append((fut.result(), o, f))
            except Exception as e:  # noqa: BLE001
                failed.append((f, f"submit failed: {e}"))
    print(f"submitted {len(submitted)} ({len(failed)} submit failures)")

    # Phase 2 — poll each job to completion and download.
    print("phase 2/2: polling + downloading results...")
    ok = 0
    with cf.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {
            ex.submit(poll_and_download, jid, o, args): src
            for jid, o, src in submitted
        }
        for i, fut in enumerate(cf.as_completed(futs), 1):
            src = futs[fut]
            success, info = fut.result()
            (ok := ok + 1) if success else failed.append((src, info))
            print(f"[{i}/{len(submitted)}] {'ok ' if success else 'FAIL'} {src.name}  {info}")
    return ok, failed


def main() -> int:
    p = argparse.ArgumentParser(description="Batch background removal client.")
    p.add_argument("input_dir", type=Path)
    p.add_argument("-o", "--out", type=Path, default=None)
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument(
        "--background", default="transparent",
        choices=["transparent", "white", "black"],
    )
    p.add_argument("--format", default="png", choices=["png", "webp"])
    p.add_argument("-c", "--concurrency", type=int, default=8)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument(
        "--async", dest="async_mode", action="store_true",
        help="Use the async job queue (POST /v1/jobs) — the design for bursty batches",
    )
    p.add_argument("--poll-interval", type=float, default=0.3)
    args = p.parse_args()

    in_dir: Path = args.input_dir
    if not in_dir.is_dir():
        print(f"error: {in_dir} is not a directory", file=sys.stderr)
        return 2
    out_dir: Path = args.out or in_dir.parent / f"{in_dir.name}_cutout"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Health check up front so we fail fast with a clear message.
    try:
        with urllib.request.urlopen(f"{args.url}/health", timeout=5) as r:
            health = json.loads(r.read())
        if not health.get("ready"):
            print(f"error: service not ready: {health}", file=sys.stderr)
            return 1
        print(f"service: {args.url}  backend={health.get('backend')}")
    except Exception as e:  # noqa: BLE001
        print(f"error: cannot reach service at {args.url}: {e}", file=sys.stderr)
        return 1

    images = sorted(
        f for f in in_dir.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS
    )
    ext = ".png" if args.format == "png" else ".webp"
    todo = []
    skipped = 0
    for f in images:
        out_path = out_dir / (f.stem + ext)
        if out_path.exists() and not args.overwrite:
            skipped += 1
            continue
        todo.append((f, out_path))

    mode = "async (job queue)" if args.async_mode else "sync"
    print(
        f"images={len(images)} to_process={len(todo)} skipped={skipped} "
        f"-> {out_dir}  (mode={mode}, concurrency={args.concurrency}, bg={args.background})"
    )
    if not todo:
        return 0

    start = time.perf_counter()
    ok, failed = (run_async if args.async_mode else run_sync)(todo, args)
    elapsed = time.perf_counter() - start
    print(
        f"\ndone: {ok} ok, {len(failed)} failed in {elapsed:.1f}s "
        f"({elapsed / max(ok, 1):.2f}s/img)  -> {out_dir}"
    )
    if failed:
        log = out_dir / "_failures.log"
        log.write_text("\n".join(f"{p}\t{msg}" for p, msg in failed))
        print(f"failures logged to {log}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
