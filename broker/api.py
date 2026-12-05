"""HTTP API for the Job Broker (FastAPI). Endpoints are documented in the README.

Run:  uvicorn broker.api:main_app --factory      (state in ./broker.db)
Docs: http://127.0.0.1:8000/docs

Time is simulated: it only moves with POST /clock/advance (or a test calling the
broker), so behaviour is deterministic and nothing sleeps.
"""
from __future__ import annotations

import os
import threading
from datetime import timedelta
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, Field

from retrieval.search import FailureIndex

from .costs import cost_report
from .engine import (
    Config, IdempotencyConflict, InvalidTransition, NotFound, ValidationError,
)
from .provider import FakeProvider
from .store import open_broker
from .trace import DEFAULT_EPOCH

DATA = Path(__file__).resolve().parents[1] / "data"


class SubmitJob(BaseModel):
    team: str = Field(..., min_length=1, examples=["vision"])
    gpus: int = Field(..., examples=[2])
    estimated_minutes: float = Field(..., gt=0, examples=[60])
    priority: Literal["low", "normal", "high"] = "normal"
    client_key: Optional[str] = Field(None, description="Idempotency key; the Idempotency-Key header also works")
    actual_minutes: Optional[float] = Field(None, gt=0, description="Simulation only: real run time (defaults to the estimate)")


class Complete(BaseModel):
    outcome: Literal["succeeded", "failed"] = "succeeded"


class Advance(BaseModel):
    minutes: float = Field(..., gt=0, le=60 * 24 * 30)


class Search(BaseModel):
    text: str = Field(..., min_length=1, description="A failed job's log or a free-text question")
    k: int = Field(5, ge=1, le=20)


def iso(minutes: float | None) -> str | None:
    if minutes is None:
        return None
    return (DEFAULT_EPOCH + timedelta(minutes=minutes)).isoformat().replace("+00:00", "Z")


def job_view(j) -> dict:
    return {
        "id": j.id, "team": j.team, "gpus": j.gpus, "priority": j.priority.value,
        "estimated_minutes": j.estimated_minutes, "status": j.status.value,
        "node_id": j.node_id, "client_key": j.client_key,
        "submitted_at": iso(j.submitted_at), "started_at": iso(j.started_at),
        "ended_at": iso(j.ended_at),
        "wait_minutes": None if j.started_at is None else round(j.started_at - j.submitted_at, 2),
    }


def node_view(n) -> dict:
    return {
        "id": n.id, "type": n.node_type, "state": n.state.value, "team": n.team,
        "total_gpus": n.total_gpus, "used_gpus": n.used_gpus, "running_jobs": list(n.running),
        "launched_at": iso(n.launched_at), "ready_at": iso(n.ready_at), "ended_at": iso(n.ended_at),
        "idle_since": iso(n.idle_since),
    }


def create_app(db_path: str | Path = "broker.db", config: Config | None = None,
               provider: FakeProvider | None = None) -> FastAPI:
    broker, _store = open_broker(db_path, config, provider)
    index = FailureIndex.from_jsonl(DATA / "01b_failure_logs.jsonl")
    lock = threading.Lock()        # one writer at a time: the broker is not thread-safe
    app = FastAPI(title="Job Broker", version="1.0")

    def errors(fn):
        try:
            with lock:
                return fn()
        except NotFound as e:
            raise HTTPException(404, str(e))
        except ValidationError as e:
            raise HTTPException(422, str(e))
        except (IdempotencyConflict, InvalidTransition) as e:
            raise HTTPException(409, str(e))

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.post("/jobs", status_code=201)
    def submit(body: SubmitJob, response: Response,
               idempotency_key: Optional[str] = Header(None)):
        key = body.client_key or idempotency_key

        def go():
            job, created = broker.submit(body.team, body.gpus, body.estimated_minutes,
                                         body.priority, key, body.actual_minutes)
            if not created:
                response.status_code = 200
            return job_view(job)
        return errors(go)

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str):
        return errors(lambda: job_view(broker._job(job_id)))

    @app.get("/jobs")
    def list_jobs(status: Optional[str] = None, team: Optional[str] = None):
        def go():
            js = [j for j in broker.jobs.values()
                  if (status is None or j.status.value == status) and (team is None or j.team == team)]
            return [job_view(j) for j in js]
        return errors(go)

    @app.post("/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        return errors(lambda: job_view(broker.cancel(job_id)))

    @app.post("/jobs/{job_id}/complete")
    def complete(job_id: str, body: Complete):
        return errors(lambda: job_view(broker.complete(job_id, body.outcome)))

    @app.get("/queue")
    def queue():
        return errors(lambda: [job_view(j) for j in broker.queue()])

    @app.get("/nodes")
    def nodes(include_ended: bool = False):
        def go():
            ns = broker.nodes.values() if include_ended else broker.alive_nodes()
            return [node_view(n) for n in ns]
        return errors(go)

    @app.get("/cost")
    def cost(start_minutes: Optional[float] = None, end_minutes: Optional[float] = None):
        def go():
            r = cost_report(broker, start_minutes, end_minutes)
            r["window"]["start_iso"] = iso(r["window"]["start"])
            r["window"]["end_iso"] = iso(r["window"]["end"])
            return r
        return errors(go)

    @app.get("/clock")
    def clock():
        return {"now_minutes": broker.now, "now": iso(broker.now)}

    @app.post("/clock/advance")
    def advance(body: Advance):
        def go():
            broker.advance(body.minutes)
            return {"now_minutes": broker.now, "now": iso(broker.now)}
        return errors(go)

    @app.post("/failures/search")
    def search(body: Search):
        results = index.search(body.text, k=body.k)
        return {"results": results,
                "message": None if results else "No similar past failure found."}

    app.state.broker = broker
    return app


def main_app() -> FastAPI:
    """Factory for uvicorn: state lives in $BROKER_DB (default ./broker.db)."""
    return create_app(os.environ.get("BROKER_DB", "broker.db"))
