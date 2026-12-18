# SQLSage application image: CLI + HTTP API, CPU-only, fully offline once built.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf-cache

WORKDIR /app

# CPU-only PyTorch first: the default wheel bundles CUDA and is several GB larger.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY pyproject.toml README.md ./
COPY sqlsage ./sqlsage
RUN pip install ".[all]"

# Bake the embedding model into the image so the container never needs the network
# at query time (indexing included).
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('${EMBEDDING_MODEL}')" \
    && chmod -R a+rX /opt/hf-cache

COPY config.yaml ./
COPY examples ./examples

RUN useradd --create-home --uid 1000 sqlsage && mkdir -p /data && chown sqlsage /data
USER sqlsage

# Indexes live on a volume; the HF cache stays read-only in the image.
ENV SQLSAGE_INDEX_DIR=/data/index \
    HF_HUB_OFFLINE=1 \
    SQLSAGE_SERVER_HOST=0.0.0.0

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

ENTRYPOINT ["sqlsage"]
CMD ["serve"]
