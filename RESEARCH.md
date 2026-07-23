# Background Removal — State-of-the-Art Research & Model Selection

**Date:** 2026-07-22
**Context:** Commercial web service for automated photo background removal.
**Goal:** Identify the SOTA approach, weigh it against commercial constraints, and pick the engine we build on.

> 🇷🇺 Русская версия: [RESEARCH.ru.md](./RESEARCH.ru.md)

---

## 1. Problem definition

"Background removal" is, technically, **class-agnostic foreground/alpha estimation**: given an arbitrary photo, produce a per-pixel alpha matte separating the salient foreground subject from everything else, and composite the foreground onto transparency (RGBA PNG).

It sits at the intersection of three research communities, and the terminology matters when reading benchmarks:

| Task | What it optimizes | Output | Relevance |
|------|-------------------|--------|-----------|
| **Salient Object Detection (SOD)** | Find the visually dominant object | Binary-ish mask | Good enough for hard-edged objects |
| **Dichotomous Image Segmentation (DIS)** | High-accuracy, high-resolution foreground extraction with fine structure (hair, mesh, holes) | High-res mask | **The core task for our product** |
| **Image Matting** | Solve `I = αF + (1−α)B` for a *soft* alpha | Continuous alpha | Best for hair/fur/motion blur/semi-transparency |

A commercial "remove background" button is judged almost entirely on **edge quality** — hair strands, fur, thin structures, and semi-transparent regions — because that is where cheap tools visibly fail. So we care most about **DIS + matting**, not coarse segmentation.

### Non-goals (informing the model choice)
- Interactive, prompt-driven cutouts (a click/box) → that is **SAM/SAM 2** territory. SAM produces *object* masks, not soft alpha mattes, and needs a prompt. Great for editors, wrong tool for a one-shot "remove background" API.
- Video matting (temporal consistency) → out of scope for v1 (still photos), but the chosen architecture leaves room for it.

---

## 2. Landscape of approaches (2020 → 2025)

### Classical / early deep (baseline, mostly legacy)
- **U²-Net (2020)** — nested U-structure SOD network. The workhorse behind the popular [`rembg`](https://github.com/danielgatis/rembg) library. Fast, small, Apache/MIT-friendly weights, but **coarse edges** and 320×320-ish internal resolution → hair looks "cut with scissors." Still a fine *low-cost fallback*.
- **IS-Net / DIS (2022)** — introduced the DIS task + dataset; sharper than U²-Net. Available as a `rembg` session (`isnet-general-use`). Good quality/speed balance, permissive.
- **MODNet / Robust Video Matting** — trimap-free *matting* nets, strong on soft edges but tuned for portraits/video; less general for arbitrary product photos.

### Current SOTA (2024–2025)
- **InSPyReNet (2022, still competitive)** — inverse pyramid SOD producing high-res masks; the [`transparent-background`](https://github.com/plemeri/transparent-background) library. **MIT**, excellent quality, commercially usable. A strong pragmatic pick.
- **BiRefNet (CAAI AIR '24, ZhengPeng7)** — *Bilateral Reference for High-Resolution Dichotomous Image Segmentation.* **SOTA on the open DIS/HRSOD/COD benchmarks.** Bilateral reference (inward localization + outward high-res detail) gives it best-in-class fine-structure recovery. Actively maintained: 2025 brought **`BiRefNet_dynamic`** (robust across 256²–2304²), **`BiRefNet_HR`** (2048² high-res), and **`BiRefNet_HR-matting`** (soft matting). **License: MIT.**
- **RMBG-1.4 / RMBG-2.0 (BRIA AI)** — RMBG-2.0 is *built on the BiRefNet architecture*, trained on 15K+ **licensed** images, and on BRIA's own benchmark **outperforms open BiRefNet (~90% vs ~85%)**, making it arguably the single highest-quality model available today. **License: CC BY-NC 4.0 — non-commercial. Commercial use requires a paid agreement with BRIA.**

### Segment-anything family (adjacent, not a drop-in)
- **SAM / SAM 2 (Meta)** — Apache-2.0, phenomenal promptable segmentation, but: needs a prompt, outputs hard object masks (no soft alpha), and is heavier. Useful as an *optional* "click to refine" feature later, not as the default engine.

---

## 3. Quality vs. license — the commercial crux

For a **commercial** product, the license is a hard gate, not a footnote. The highest-quality model (RMBG-2.0) is **not free to use commercially**. The decision reduces to:

| Model | Quality (edges/hair) | Resolution | License | Commercial use | Runtime cost |
|-------|:---:|:---:|---|---|---|
| **RMBG-2.0** (BRIA) | ★★★★★ (SOTA) | High | CC BY-NC 4.0 | 💳 Paid agreement required | GPU-heavy |
| **BiRefNet** (MIT) | ★★★★☆ (SOTA-open) | Up to 2048² | **MIT** | ✅ **Free** | GPU-preferred |
| **InSPyReNet** | ★★★★☆ | High | **MIT** | ✅ Free | Medium |
| **IS-Net / DIS** (rembg) | ★★★☆ | ~1024 | MIT/Apache | ✅ Free | Low (CPU-OK) |
| **U²-Net** (rembg default) | ★★☆ | ~320 | MIT | ✅ Free | Very low |
| **SAM 2** | n/a (needs prompt) | High | Apache-2.0 | ✅ Free | High |

> ⚠️ **Licensing caveat to track in production:** a model repo's license (e.g. MIT code) can differ from its **weights** license and its **training-data** license. BiRefNet's code + published general weights are MIT; some checkpoints are fine-tuned on datasets (e.g. DIS5K) with their own terms. Before launch, legal should confirm the *exact checkpoint* we ship is clean for commercial redistribution. This is exactly the trap RMBG closes by selling licensed-data models.

---

## 4. Decision

**Primary engine: BiRefNet (MIT).**

Rationale:
1. **SOTA among commercially-usable models.** It is the model RMBG-2.0 itself is built on; we get ~85–90% of the very best quality with **zero licensing cost or legal entanglement**.
2. **Best fine-structure recovery** (hair, fur, thin objects) among free options — precisely the axis customers judge us on.
3. **Actively maintained**, with dynamic-resolution and matting variants we can adopt as we scale image sizes.
4. **Self-hostable** → no per-image vendor fees, full control of latency/privacy (important for a commercial API's unit economics and for customers with data-residency needs).

**Design decision: keep the model behind a pluggable interface.** Concretely:

- `BiRefNetRemover` — the production/SOTA path (torch + `transformers`, GPU-accelerated, CPU-capable).
- `RembgRemover` — MIT `rembg` (`isnet-general-use` / `birefnet` sessions); CPU-friendly, the **fallback tier for GPU-less hosts / a cheap product tier**.
- `StubRemover` — deterministic, dependency-free; used in CI/tests so the full pipeline is testable without downloading gigabytes of weights.

This lets us (a) run and test everywhere immediately, (b) ship BiRefNet in production, and (c) later A/B a **BRIA commercial license** or an internally fine-tuned checkpoint by adding one class — no API changes. It also naturally supports a **tiered product** (fast/cheap model for free users, SOTA for paid).

### What we explicitly are *not* doing (and why)
- **Not** shipping RMBG-2.0 by default — non-commercial license. (Left as a paid-tier drop-in.)
- **Not** using SAM as the default — wrong output shape (needs a prompt, no soft alpha). Candidate for a future "refine/click" feature.
- **Not** training our own model for v1 — no data or ROI justification yet; revisit once we have volume + labeled failure cases.

---

## 5. From model to *product*: what actually matters in a commercial service

The model is ~30% of the problem. The rest is engineering that this service addresses:

- **Inference architecture.** Model loaded **once** at startup (warm), not per-request. GPU where available, CPU fallback. Batch/async under load.
- **Throughput & cost.** Background removal is CPU/GPU-bound and slow (100ms–seconds/image). A production deployment needs a **request queue + horizontal worker autoscaling** (e.g. GPU workers behind a queue) so the API stays responsive. v1 ships the synchronous path with the queue as the documented scale-out step.
- **Input hardening** (security): strict content-type/size limits, decode-bomb protection (max megapixels), format allow-list, EXIF-orientation handling, stripping metadata from outputs.
- **Output options:** transparent PNG (default), solid-color/blurred background composite, or raw alpha mask — all cheap post-processing on the same matte.
- **Observability:** structured logs, health/readiness probes, latency + error metrics — required to operate an SLA-backed commercial API.
- **Quality knobs:** inference resolution, alpha matting / edge refinement, optional mask feathering.

The implementation in this repo is a **production-shaped reference** of exactly this: a pluggable-backend FastAPI service with the operational scaffolding above, defaulting to **BiRefNet** as the production backend, with rembg (CPU) and a dependency-free stub as opt-in fallback/test engines.

---

## Sources
- [BiRefNet — GitHub (ZhengPeng7), CAAI AIR'24, MIT](https://github.com/ZhengPeng7/BiRefNet)
- [BiRefNet — Hugging Face model card](https://huggingface.co/ZhengPeng7/BiRefNet)
- [BRIA RMBG-2.0 — Hugging Face (CC BY-NC 4.0)](https://huggingface.co/briaai/RMBG-2.0)
- [BRIA benchmark: "Remove Background 2.0 outperforms the competition"](https://blog.bria.ai/benchmarking-blog/brias-new-state-of-the-art-remove-background-2.0-outperforms-the-competition)
- [rembg — GitHub (danielgatis), MIT](https://github.com/danielgatis/rembg)
- [InSPyReNet / transparent-background — GitHub (plemeri), MIT](https://github.com/plemeri/transparent-background)
- [Runware — Best Background Removal AI Models overview](https://runware.ai/collections/best-background-removal)
