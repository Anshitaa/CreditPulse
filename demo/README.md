# CreditPulse live demo

A public, always-available slice of CreditPulse: the trained fraud model behind a small FastAPI service.

| Runs in the live demo | Runs only in the full stack (`infra/docker/docker-compose.yml`) |
|---|---|
| XGBoost scorer, isotonic calibration, 40/75 decision bands | Kafka ingestion and Spark Structured Streaming |
| SHAP explanation on every decision | PostgreSQL audit store and dbt marts |
| Synthetic transactions from `data/synthetic_transactions.py` | MLflow registry, MCP servers, LLM analyst agent |
| In-memory log of the last 500 decisions | Kubernetes manifests with KEDA autoscaling (`infra/k8s`) |

All data is synthetic. The model is the synthetic-data model (AUC 0.68 by design; see the model risk card), not the IEEE-CIS model.

## Endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Health check used by the host |
| GET | `/sample` | One synthetic transaction, ready to score |
| POST | `/score` | Score a transaction; returns decision, risk score and top 5 SHAP features |
| GET | `/decisions` | Recent decisions, newest first |
| GET | `/stats` | Band counts, inference latency p50/p95, fraud caught in the window |
| WS | `/ws/scores` | Live feed, one replayed transaction every 1.5 s while a client is connected |

Interactive docs: `/docs`.

## Run locally

```bash
docker build -f demo/Dockerfile -t creditpulse-demo .
docker run -p 8080:8080 creditpulse-demo
```

## Deploy

`render.yaml` at the repo root is a Render blueprint (free plan, Docker runtime). The free plan sleeps after 15 minutes idle, so the first request after a pause takes about 30 seconds.
