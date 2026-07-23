# syntax=docker/dockerfile:1
# Default image runs the rembg (CPU) backend — a self-contained, commercially
# usable engine. For the BiRefNet GPU path, use a CUDA base image and install
# requirements-birefnet.txt (see README).
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    BGR_BACKEND=rembg

# System libs needed by Pillow / onnxruntime.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt requirements-rembg.txt ./
RUN pip install -r requirements.txt -r requirements-rembg.txt

COPY app ./app

# Run as non-root. Pre-create the model-weights cache dir owned by appuser so a
# fresh named volume mounted there inherits appuser ownership (Docker seeds an
# empty volume from the image path's contents + permissions). Without this, the
# volume is root-owned and the non-root process can't write downloaded weights.
ENV U2NET_HOME=/home/appuser/.u2net
RUN useradd --create-home appuser \
    && mkdir -p "$U2NET_HOME" \
    && chown -R appuser /app /home/appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
