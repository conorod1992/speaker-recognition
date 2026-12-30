FROM python:3.9-slim AS common

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE.md ./
COPY speaker_recognition ./speaker_recognition

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN mkdir -p /data/embeddings /data/models
VOLUME ["/data/embeddings"]
VOLUME ["/data/models"]

EXPOSE 8099

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import json, urllib.request; data=json.load(urllib.request.urlopen('http://localhost:8099/health')); assert data.get('status') == 'healthy'"

ENV HOST=0.0.0.0 \
    PORT=8099 \
    LOG_LEVEL=INFO \
    ACCESS_LOG=true \
    CPU_THREADS=1 \
    EMBEDDINGS_DIR=/data/embeddings \
    MODEL_CACHE_DIR=/data/models \
    SHADOW_ENGINE=none \
    API_TOKEN= \
    ALLOW_INSECURE_REMOTE=false

CMD ["python", "-m", "speaker_recognition"]

# Build with --target campplus to omit Torch, Resemblyzer and SpeechBrain.
FROM common AS campplus

# Build the WebRTC extension without keeping the compiler in the image.
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && \
    uv pip install --system --no-cache ".[campplus]" && \
    python -c "import webrtcvad; webrtcvad.Vad(3)" && \
    apt-get purge -y --auto-remove gcc libc6-dev && rm -rf /var/lib/apt/lists/*
ENV PRIMARY_ENGINE=campplus

FROM common AS full

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    build-essential \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN uv pip install --system --no-cache ".[server,campplus]" && \
    uv pip install --system --no-cache \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      "torch==2.8.0+cpu" \
      "torchaudio==2.8.0" \
      "speechbrain==1.1.0" \
      "huggingface-hub==1.5.0"
