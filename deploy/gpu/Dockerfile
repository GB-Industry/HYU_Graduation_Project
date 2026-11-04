FROM ghcr.io/astral-sh/uv:0.11.26 AS uv
FROM nvidia/cuda:12.9.1-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv ca-certificates libegl1 libgl1 libglib2.0-0 libglfw3 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv
RUN python3.12 -m venv /opt/venv
WORKDIR /app
COPY requirements-gpu.in requirements-gpu.lock /app/
RUN uv pip install --python /opt/venv/bin/python --require-hashes --only-binary :all: -r requirements-gpu.lock
COPY src /app/src
COPY configs /app/configs
COPY scripts /app/scripts
RUN groupadd --gid 10001 learner && useradd --uid 10001 --gid learner --no-create-home learner \
    && mkdir /artifacts /tmp/learner-cache \
    && chown learner:learner /artifacts /tmp/learner-cache
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    JAX_PLATFORMS=cuda \
    CUDA_VISIBLE_DEVICES=0 \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    WARP_CACHE_PATH=/tmp/learner-cache/warp \
    JAX_COMPILATION_CACHE_DIR=/tmp/learner-cache/jax \
    HOME=/tmp/learner-cache
USER learner
ENTRYPOINT ["/opt/venv/bin/python", "-B", "/app/scripts/train_gpu_climbing.py"]
CMD ["--proposal"]
