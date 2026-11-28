# Slim image for the public live demo. Build from the repo root:
#   docker build -f demo/Dockerfile -t creditpulse-demo .
FROM python:3.13-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CREDITPULSE_MODEL_DIR=/app/demo/artifacts

COPY demo/requirements.txt demo/requirements.txt
RUN pip install --no-cache-dir -r demo/requirements.txt

COPY api/routers/score.py api/routers/score.py
COPY api/routers/__init__.py api/routers/__init__.py
COPY models/fraud_detector.py models/fraud_detector.py
COPY data/synthetic_transactions.py data/synthetic_transactions.py
COPY demo demo

RUN adduser --disabled-password --gecos "" appuser
USER appuser

# Render injects PORT; default for local runs.
CMD ["sh", "-c", "uvicorn demo.app:app --host 0.0.0.0 --port ${PORT:-8080}"]
