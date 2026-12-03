FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep the container image lean.
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY pyproject.toml README.md ./
COPY src ./src
COPY app ./app
COPY sql ./sql
COPY scripts ./scripts
COPY eval/queries.jsonl ./eval/queries.jsonl
COPY data/demo_seed ./data/demo_seed

RUN pip install ".[ui]"

EXPOSE 8000 8501

CMD ["sh", "-c", "python scripts/seed_demo.py && uvicorn app.api:app --host 0.0.0.0 --port 8000"]
