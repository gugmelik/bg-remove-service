# Background Removal Service

A production-shaped web service that removes the background from photos and
returns a transparent cutout.

- **SOTA engine:** [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) — MIT-licensed,
  state-of-the-art *open* model for high-resolution foreground extraction.
- **Pluggable backends:** swap the model with a one-line env change
  (`birefnet` / `rembg` / `stub`) — no API changes.
- **FastAPI**, containerized, with input hardening, health/readiness, structured
  logging, a concurrency guard, and tests.

> See [`RESEARCH.md`](./RESEARCH.md) for the SOTA survey and the reasoning behind
> choosing BiRefNet for a **commercial** product (the higher-scoring RMBG-2.0 is
> non-commercial without a paid BRIA license).

---

## Quick start

The service defaults to the **BiRefNet** backend. Pick the run mode that matches
your hardware:

### Production SOTA — BiRefNet (default; GPU recommended)

```bash
pip install -r requirements-birefnet.txt   # torch, transformers, ...
BGR_DEVICE=cuda uvicorn app.main:app --port 8000     # backend=birefnet by default
```

### CPU fallback — rembg (MIT, no GPU)

```bash
pip install -r requirements-rembg.txt
BGR_BACKEND=rembg uvicorn app.main:app --port 8000
```

### Zero-config smoke test — stub (no ML deps)

Exercises the full HTTP + image pipeline with a fake matte, so you can stand the
service up instantly (also what the test suite uses):

```bash
pip install -r requirements-dev.txt
BGR_BACKEND=stub make run
curl localhost:8000/health
```

### Docker

```bash
# Default: BiRefNet on GPU (needs an NVIDIA GPU + nvidia-container-toolkit)
docker compose up --build

# No GPU? Opt into the rembg CPU fallback profile:
docker compose --profile cpu up --build bg-remove-cpu
```

---

## API

### `POST /v1/remove-background`

Multipart form. Provide the image as **either** a file upload **or** a URL
(exactly one — both or neither → `422`).

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `image` | file | — | JPEG / PNG / WebP (upload) |
| `image_url` | string | — | http(s) URL to fetch instead of uploading |
| `background` | enum | `transparent` | `transparent` \| `white` \| `black` |
| `output_format` | enum | `png` | `png` \| `webp` (both lossless, alpha-capable) |

Returns the cutout as an image (synchronous). Metadata is in response headers
(`X-Backend`, `X-Inference-Ms`, `X-Image-Width`, `X-Image-Height`, `X-Cache`,
`X-Request-ID`).

```bash
# From a local file
curl -X POST localhost:8000/v1/remove-background \
  -F "image=@photo.jpg" \
  -F "background=transparent" \
  -o cutout.png

# From a URL
curl -X POST localhost:8000/v1/remove-background \
  -F "image_url=https://example.com/photo.jpg" \
  -o cutout.png
```

> **URL fetching is SSRF-guarded:** only http(s), and private / loopback /
> link-local / cloud-metadata addresses are blocked by default. Toggle with
> `BGR_ALLOW_URL_INPUT` and `BGR_BLOCK_PRIVATE_NETWORK`.

Error responses are JSON: `{"error": "...", "code": "..."}` with appropriate
status codes (`413` too large, `415` unsupported type, `422` invalid/oversized
image, `503` backend loading, `504` inference timeout).

### `POST /v1/jobs` — async (submit-and-poll)

Same fields as above (`image` **or** `image_url`), but returns immediately with a
job id (HTTP `202`) instead of blocking. Use for bursty / large workloads. Then
poll and fetch:

- `GET /v1/jobs/{job_id}` → `{status: queued|processing|done|error, ...}`
- `GET /v1/jobs/{job_id}/result` → the cutout image (`409` if not finished yet)

```bash
JOB=$(curl -s -X POST localhost:8000/v1/jobs -F "image=@photo.jpg" | jq -r .job_id)
curl -s localhost:8000/v1/jobs/$JOB                       # -> status
curl -s localhost:8000/v1/jobs/$JOB/result -o cutout.png  # when done
```

### `GET /metrics`

Prometheus exposition — request/inference latency, cache hit/miss, error counts,
and `bgremove_queue_depth` (for autoscaling). `404` if metrics are disabled.

### `GET /health`

Liveness + readiness. Returns `200` with `ready: false` while weights load, so
orchestrators can gate traffic until the model is warm.

Interactive docs (Swagger UI) at `/docs`.

---

## Configuration

All settings are environment variables prefixed `BGR_` (see [`.env.example`](./.env.example)).
Key ones:

| Variable | Default | Purpose |
|----------|---------|---------|
| `BGR_BACKEND` | `birefnet` | `birefnet` (SOTA) \| `rembg` (CPU fallback) \| `stub` (tests) |
| `BGR_DEVICE` | `auto` | `auto` \| `cpu` \| `cuda` (BiRefNet) |
| `BGR_MAX_UPLOAD_BYTES` | `15728640` | Reject larger uploads (413) |
| `BGR_MAX_MEGAPIXELS` | `40` | Decode-bomb guard (422) |
| `BGR_ALLOW_URL_INPUT` | `true` | Accept `image_url` input |
| `BGR_BLOCK_PRIVATE_NETWORK` | `true` | SSRF guard: block private/loopback fetch targets |
| `BGR_MAX_CONCURRENT_INFERENCES` | `2` | Bounds the inference thread pool |
| `BGR_INFERENCE_TIMEOUT_SECONDS` | `60` | Per-request inference timeout (504) |
| `BGR_CACHE_ENABLED` / `BGR_CACHE_MAX_ENTRIES` | `true` / `256` | Content-hash result cache |
| `BGR_JOB_QUEUE_ENABLED` / `BGR_JOB_WORKERS` | `true` / `0` (=inferences) | Async job queue + worker count |
| `BGR_JOB_TTL_SECONDS` | `3600` | How long finished jobs/results are kept |
| `BGR_METRICS_ENABLED` | `true` | Expose Prometheus `/metrics` |

---

## Architecture

```
app/
  main.py                 FastAPI app, lifespan (loads model once), error mapping
  config.py               Env-driven settings
  api/routes.py           Endpoints: sync, async jobs, /metrics, /health
  schemas.py              Response models
  core/
    backends/
      base.py             BackgroundRemover interface (the seam)
      birefnet.py         SOTA production engine (torch + transformers)
      rembg_backend.py    MIT CPU engine
      stub.py             Dependency-free engine for CI/dev
      factory.py          BGR_BACKEND -> concrete backend
    remover_service.py    Orchestration: cache lookup, concurrency guard, timeout
    cache.py              ResultCache seam (content-hash LRU; Redis-ready)
    jobs.py               JobManager: async queue, worker pool, JobStore seam
    metrics.py            Prometheus instruments (graceful no-op if unavailable)
    image_ops.py          Decode/validate/compose/encode (Pillow, all in one place)
    errors.py             Domain errors -> HTTP status codes
tests/                    pytest, run against the stub backend (no model download)
```

**Why this shape (for a commercial service):**

- **One seam for the model.** Everything depends on `BackgroundRemover`, so
  upgrading to a fine-tuned checkpoint — or dropping in a licensed RMBG-2.0 for a
  paid tier — is a single new class. Supports a tiered product (cheap model for
  free users, SOTA for paid) with no rewrites.
- **Model loaded once, inference off the event loop.** Weights load at startup
  (readiness gates traffic); each blocking inference runs in a bounded thread
  pool with a semaphore + timeout so one slow/huge image can't stall the API or
  thrash the GPU.
- **Input hardening first.** Content-type allow-list, streaming byte cap, and a
  megapixel ceiling run *before* the model is touched — cheap rejection of abuse
  and decompression bombs. Output is re-encoded from pixels, dropping input EXIF/
  metadata.

## Testing

```bash
make test          # BGR_BACKEND=stub pytest — no weights downloaded
```

Covers the HTTP contract (success, transparent vs. solid background, and the
415/422 rejection paths) and the image-ops unit layer.

## Scaling (path to production)

Background removal is compute-bound (~100 ms–seconds/image). The scale-out items
below are **implemented in this repo** as in-process, pluggable components, with
the seams where distributed infra (Redis, S3, an autoscaler) drops in:

1. ✅ **Async job queue** — `POST /v1/jobs` accepts the upload, enqueues it, and
   returns a job id; a worker pool runs the *same* `RemoverService`. In-process
   `asyncio.Queue` + `JobStore` today ([jobs.py](app/core/jobs.py)); swap the
   queue for Redis/SQS so **separate GPU worker processes** consume it, and the
   `JobStore` for Redis/DB so jobs survive restarts and are shared across replicas.
2. ✅ **Content-hash cache** — identical uploads (bytes + options) skip the model
   and return instantly ([cache.py](app/core/cache.py), `X-Cache: hit|miss`).
   In-memory LRU today; the `ResultCache` interface takes a Redis backend for a
   shared, cross-replica cache.
3. ✅ **Observability** — Prometheus `/metrics` at the `RemoverService` boundary
   ([metrics.py](app/core/metrics.py)): request/inference latency histograms,
   cache hit/miss, error counts, and **`bgremove_queue_depth`** — plus the
   per-request structured `processed …` log line.
4. 🔧 **GPU worker autoscaling** *(infra)* — key a KEDA/HPA scaler on
   `bgremove_queue_depth` (already exported). Micro-batching multiple images per
   forward pass is the next throughput lever.
5. 🔧 **Object storage** *(infra)* — for very large images, store inputs/outputs
   in S3/GCS and pass signed URLs; the `JobStore` result field is the seam where
   a blob store replaces in-memory bytes.

## License / commercial note

The service code is yours to license. The **default engines (BiRefNet, rembg,
InSPyReNet) are MIT** and commercially usable. Before shipping, confirm the exact
BiRefNet *checkpoint* you deploy is clean for commercial use (weights/training-data
terms can differ from the MIT code). RMBG-2.0 requires a paid BRIA agreement — see
[`RESEARCH.md`](./RESEARCH.md).
