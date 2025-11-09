# syntax=docker/dockerfile:1

########## builder ##########
FROM python:3.11-slim AS builder
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --upgrade pip \
 # CPU-only torch (saves hundreds of MB)
 && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.3.1 \
 # install the rest from your requirements (uvicorn without [standard] now)
 && pip install --no-cache-dir -r requirements.txt \
 && rm -rf /root/.cache

########## runtime ##########
FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONOPTIMIZE=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/hf_home TRANSFORMERS_CACHE=/app/hf_home SENTENCE_TRANSFORMERS_HOME=/app/hf_home
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV PATH="/opt/venv/bin:$PATH"
COPY --from=builder /opt/venv /opt/venv

# prune site-packages of tests/pyc to slim further
RUN find /opt/venv -type d -name "__pycache__" -prune -exec rm -rf {} + \
 && find /opt/venv -type f -name "*.pyc" -delete \
 && find /opt/venv/lib -maxdepth 4 -type d \( -name "tests" -o -name "test" \) -prune -exec rm -rf {} +

# copy app code only (no data/models)
COPY rag_pipe.py service.py eval.py overfit_check.py ./
COPY evalset.jsonl ./evalset.jsonl
RUN mkdir -p /app/store /app/hf_home

EXPOSE 8000
CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8000"]
