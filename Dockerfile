# CPU image.  Build:  docker build -t genetic-bike .
# Run:               docker run --rm -v "$PWD/runs:/app/runs" genetic-bike evolve --config configs/default.yaml
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg

# g++ is used by torch.compile to build the fused CPU kernels
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch wheels are ~5x smaller than the default CUDA ones
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

COPY configs ./configs

VOLUME ["/app/runs"]
ENTRYPOINT ["genetic-bike"]
CMD ["evolve", "--config", "configs/quick.yaml"]
