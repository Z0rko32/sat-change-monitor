# Stage 1: Build frontend
FROM node:20-alpine AS frontend-builder

WORKDIR /frontend
COPY frontend/package*.json ./
RUN if [ -f package-lock.json ]; then npm ci --no-audit --no-fund; else npm install --no-audit --no-fund; fi
COPY frontend/ ./
RUN npm run build

# Stage 2: Install Python dependencies
FROM python:3.11-slim AS python-builder

ENV PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml .
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install . "segmentation-models-pytorch>=0.3.3"

# Stage 3: Final runtime image
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SAT_MANIFEST_PATH=/app/demo_cases/manifest.csv

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --no-log-init --shell /bin/false appuser

COPY --from=python-builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=python-builder /usr/local/bin /usr/local/bin

USER appuser

COPY --chown=appuser:appuser models ./models
ARG WEIGHTS_URL=""
RUN python <<'EOF'
import os
import sys
import urllib.request

p = "models/best.pt"
url = os.environ.get("WEIGHTS_URL", "").strip()

if os.path.exists(p):
    print(f"Using local {p}")
elif url:
    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, p)
else:
    sys.exit("Error: models/best.pt missing and WEIGHTS_URL not supplied")
EOF

COPY --chown=appuser:appuser --from=frontend-builder /frontend/dist ./frontend/dist
COPY --chown=appuser:appuser demo_cases ./demo_cases
COPY --chown=appuser:appuser src ./src

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
