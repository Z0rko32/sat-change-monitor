FROM node:20-alpine AS frontend-builder

WORKDIR /frontend
COPY frontend/package*.json ./
RUN if [ -f package-lock.json ]; then npm ci; else npm install; fi
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SAT_MANIFEST_PATH=/app/demo_cases/manifest.csv

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir "segmentation-models-pytorch>=0.3.3"

RUN apt-get update \
    && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*

COPY src ./src
COPY --from=frontend-builder /frontend/dist ./frontend/dist
COPY models ./models
ARG WEIGHTS_URL=https://github.com/Z0rko32/sat-change-monitor/releases/download/v0.2-weights/best.pt
RUN python -c "import os, urllib.request; p = 'models/best.pt'; print('Using local', p) if os.path.exists(p) else (print('Downloading', os.environ['WEIGHTS_URL']), urllib.request.urlretrieve(os.environ['WEIGHTS_URL'], p))"
COPY demo_cases ./demo_cases
COPY tests/fixtures ./tests/fixtures

RUN python -m tests.fixtures.generate_fixtures

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
