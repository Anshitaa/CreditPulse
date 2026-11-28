"""
CreditPulse live demo: the scoring service on its own.

The full system streams Kafka through Spark into this model and writes every
decision to PostgreSQL. A free web host cannot run Kafka, Spark or a database,
so this service keeps the part that matters to a visitor:

  - the same trained XGBoost model, isotonic calibration and 40/75 bands
  - the same SHAP explanation on every decision
  - the same synthetic transaction generator the Kafka producer uses
  - an in-memory decision log (last 500) instead of the PostgreSQL audit table

Start locally:
    uvicorn demo.app:app --port 8080
"""

from __future__ import annotations

import asyncio
import os
import time
from collections import Counter, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import numpy as np
from fastapi import FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from api.routers.score import ScoreResponse, TransactionRequest
from data.synthetic_transactions import generate_accounts, generate_merchants, generate_transactions
from models.fraud_detector import load_model, score_transaction

LOG_SIZE = 500
REPLAY_POOL = 5_000
FEED_INTERVAL_S = float(os.environ.get("DEMO_FEED_INTERVAL_S", "1.5"))
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get(
        "DEMO_ALLOWED_ORIGINS",
        "https://anshitabhardwaj.vercel.app,http://localhost:3000",
    ).split(",")
    if o.strip()
]


class DemoState:
    def __init__(self) -> None:
        self.model = self.label_encoder = self.explainer = None
        self.pool: list[dict] = []
        self.cursor = 0
        self.log: deque[dict] = deque(maxlen=LOG_SIZE)
        self.clients: set[WebSocket] = set()
        self.started_at = datetime.now(timezone.utc)
        self.scored_total = 0

    def next_txn(self) -> dict:
        txn = self.pool[self.cursor % len(self.pool)]
        self.cursor += 1
        return txn

    def score(self, txn: dict, source: str, actual_fraud: bool | None = None) -> dict:
        result = score_transaction(txn, self.model, self.label_encoder, self.explainer)
        result.update(
            account_id=txn["account_id"],
            amount=txn["amount"],
            merchant_category=txn["merchant_category"],
            scored_at=datetime.now(timezone.utc).isoformat(),
            spec_ref="CREDIT-001",
            source=source,
            actual_fraud=actual_fraud,
        )
        self.log.appendleft(result)
        self.scored_total += 1
        return result

    async def broadcast(self, message: dict) -> None:
        for ws in list(self.clients):
            try:
                await ws.send_json(message)
            except Exception:
                self.clients.discard(ws)


state = DemoState()


def _build_pool() -> list[dict]:
    """Pre-generate transactions with the project's own generator so velocity
    and amount-ratio features look like the training data, then replay them."""
    rng = np.random.default_rng(42)
    accounts = generate_accounts(1_000, rng)
    merchants = generate_merchants(100, rng)
    txns = generate_transactions(accounts, merchants, REPLAY_POOL, rng, datetime(2026, 1, 1))
    rng.shuffle(txns)
    return [
        {
            "txn_id": t.txn_id,
            "account_id": t.account_id,
            "merchant_id": t.merchant_id,
            "amount": t.amount,
            "merchant_category": t.merchant_category,
            "is_foreign_merchant": t.is_foreign_merchant,
            "hour_of_day": t.hour_of_day,
            "day_of_week": t.day_of_week,
            "txn_velocity_1h": t.txn_velocity_1h,
            "amount_vs_avg_ratio": t.amount_vs_avg_ratio,
            "is_fraud": t.is_fraud,
        }
        for t in txns
    ]


async def _feed_loop() -> None:
    """Score one replayed transaction per tick, but only while someone watches."""
    while True:
        await asyncio.sleep(FEED_INTERVAL_S)
        if not state.clients:
            continue
        txn = state.next_txn()
        result = state.score(txn, source="feed", actual_fraud=txn["is_fraud"])
        await state.broadcast(result)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.model, state.label_encoder, state.explainer = load_model()
    state.pool = _build_pool()
    # Warm the log so the first visitor sees history, not an empty table.
    for _ in range(60):
        txn = state.next_txn()
        state.score(txn, source="feed", actual_fraud=txn["is_fraud"])
    task = asyncio.create_task(_feed_loop())
    yield
    task.cancel()


app = FastAPI(
    title="CreditPulse live demo",
    description="Fraud scoring with SHAP explanations. Synthetic transactions only.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def latency_header(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Latency-MS"] = str(round((time.perf_counter() - t0) * 1000, 2))
    return response


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": state.model is not None}


@app.get("/")
async def about():
    return {
        "service": "CreditPulse live demo",
        "what_runs_here": "XGBoost scorer, isotonic calibration, SHAP explanations, in-memory decision log",
        "what_runs_only_in_full_system": "Kafka, Spark Structured Streaming, PostgreSQL audit store, MLflow registry, MCP servers",
        "data": "synthetic transactions from data/synthetic_transactions.py",
        "repo": "https://github.com/Anshitaa/CreditPulse",
        "docs": "/docs",
    }


@app.post("/score", response_model=ScoreResponse)
async def score(txn: TransactionRequest):
    result = state.score(txn.model_dump(), source="visitor")
    await state.broadcast(result)
    return result


@app.get("/sample")
async def sample():
    """One replayed transaction, ready to send to /score."""
    txn = dict(state.next_txn())
    txn.pop("is_fraud")
    return txn


@app.get("/decisions")
async def decisions(limit: int = Query(50, ge=1, le=LOG_SIZE)):
    return list(state.log)[:limit]


@app.get("/stats")
async def stats():
    log = list(state.log)
    bands = Counter(d["decision"] for d in log)
    labelled = [d for d in log if d["actual_fraud"] is not None]
    flagged_fraud = [d for d in labelled if d["actual_fraud"] and d["decision"] != "CLEAR"]
    actual_fraud = [d for d in labelled if d["actual_fraud"]]
    latencies = sorted(d["inference_latency_ms"] for d in log)
    return {
        "window": len(log),
        "scored_since_start": state.scored_total,
        "started_at": state.started_at.isoformat(),
        "bands": {k: bands.get(k, 0) for k in ("CLEAR", "REVIEW", "FRAUD")},
        "fraud_caught_in_window": f"{len(flagged_fraud)}/{len(actual_fraud)}",
        "inference_ms_p50": latencies[len(latencies) // 2] if latencies else None,
        "inference_ms_p95": latencies[int(len(latencies) * 0.95)] if latencies else None,
    }


@app.websocket("/ws/scores")
async def ws_scores(websocket: WebSocket):
    origin = websocket.headers.get("origin")
    if origin and origin not in ALLOWED_ORIGINS:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    state.clients.add(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        state.clients.discard(websocket)
