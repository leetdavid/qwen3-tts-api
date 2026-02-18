# ---------------------------------------------------------------------------
# Qwen3-TTS API — GPU-enabled Docker image
# ---------------------------------------------------------------------------
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv python3.12-dev python3-pip \
    git curl build-essential && \
    rm -rf /var/lib/apt/lists/*

# Make python3.12 the default
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1 && \
    update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1

WORKDIR /app

# Install Python dependencies first (layer caching)
COPY pyproject.toml ./
RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel && \
    python -m pip install --no-cache-dir \
    "qwen-tts" \
    "fastapi[standard]" \
    "uvicorn[standard]" \
    "soundfile" \
    "huggingface_hub[cli]" \
    "pydantic>=2.0" \
    "torch>=2.1"

# Install flash-attention (optional but recommended for lower VRAM)
RUN MAX_JOBS=4 python -m pip install --no-cache-dir flash-attn --no-build-isolation || \
    echo "flash-attn build failed — will use SDPA fallback at runtime"

# ---------------------------------------------------------------------------
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv libsndfile1 && \
    rm -rf /var/lib/apt/lists/* && \
    update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1 && \
    update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.12 /usr/local/lib/python3.12
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --from=builder /usr/lib/python3.12 /usr/lib/python3.12
COPY --from=builder /usr/lib/python3/dist-packages /usr/lib/python3/dist-packages

# Copy application code
COPY main.py download_models.py ./

# Models are expected to be mounted or pre-downloaded into /app/models
# To pre-download during build (large image!), uncomment:
# RUN python download_models.py --models tokenizer 1.7b-customvoice --output-dir /app/models

ENV MODEL_DIR=/app/models
ENV DEVICE=cuda:0
ENV MODEL_SIZE=1.7B

EXPOSE 8000

# Default: start the API server with customvoice model
CMD ["python", "main.py", "--host", "0.0.0.0", "--port", "8000", "--model-variant", "customvoice"]
