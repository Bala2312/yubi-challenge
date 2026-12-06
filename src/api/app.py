"""FastAPI application: audit ingestion, querying, review workflow, monitoring.

Run: ``sentinel serve`` (or ``uvicorn src.api.app:create_app --factory``).
"""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.core.config import REPO_ROOT, get_config
from src.core.logging import get_logger
from src.evaluation.pipeline import AuditPipeline
from src.evaluation.store import REVIEW_DECISIONS, AuditStore
from src.ingestion.dedupe import DedupeIndex
from src.ingestion.loader import ingest_events
from src.monitoring.drift import drift_report
from src.monitoring.feedback import feedback_report
from src.monitoring.metrics import summarize, trends

from .auth import KeyRing, Principal, require

STATIC = Path(__file__).parent / "static"
MAX_BODY_BYTES = 5 * 1024 * 1024
MAX_BATCH = 500
log = get_logger("sentinel.api")


# ---- request models (input validation at the boundary) ---------------------
class TurnIn(BaseModel):
    turn_index: Optional[int] = Field(default=None, ge=0)
    speaker: str = Field(default="unknown", max_length=16)
    text: str = Field(default="", max_length=20000)
    timestamp: Optional[str] = Field(default=None, max_length=64)
    asr_confidence: Optional[float] = Field(default=None, ge=0, le=1)
    tool_name: Optional[str] = Field(default=None, max_length=128)
    tool_args: Optional[dict[str, Any]] = None


class ConversationIn(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=128)
    agent_id: Optional[str] = Field(default=None, max_length=128)
    session_id: Optional[str] = Field(default=None, max_length=128)
    metadata: dict[str, Any] = Field(default_factory=dict)
    turns: list[TurnIn] = Field(default_factory=list, max_length=2000)


class ReviewIn(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=128)
    decision: Literal["confirmed_violation", "false_positive", "missed_violation", "confirmed_safe"]
    categories: list[str] = Field(default_factory=list, max_length=20)
    notes: str = Field(default="", max_length=2000)


def create_app(pipeline: Optional[AuditPipeline] = None, store: Optional[AuditStore] = None,
               keyring: Optional[KeyRing] = None) -> FastAPI:
    cfg = get_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = pipeline or AuditPipeline(cfg)
        app.state.store = store or AuditStore(
            os.environ.get("SENTINEL_DB", str(REPO_ROOT / "artifacts" / "runs" / "sentinel.db")))
        app.state.keyring = keyring or KeyRing.from_env()
        app.state.dedupe = DedupeIndex(cfg.ingestion.dedupe_window)
        if app.state.pipeline.engine.ml is not None:
            app.state.pipeline.engine.ml.bundle()  # warm-load the model at startup
        yield

    app = FastAPI(title="Sentinel - Voice Agent Safety Audit", version=cfg.version,
                  lifespan=lifespan, docs_url="/docs", redoc_url=None)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        t0 = time.perf_counter()
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > MAX_BODY_BYTES:
            return JSONResponse({"detail": "request body too large"}, status_code=413)
        try:
            response = await call_next(request)
        except Exception as exc:  # noqa: BLE001 - never leak internals to clients
            log.error("unhandled_error", extra={"path": request.url.path,
                                                "error_type": type(exc).__name__})
            response = JSONResponse({"detail": "internal error"}, status_code=500)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        if not request.url.path.startswith("/docs") and request.url.path != "/openapi.json":
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
                "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        principal = getattr(request.state, "principal", None)
        # Access audit log: metadata only - never request/response bodies.
        log.info("access", extra={"method": request.method, "path": request.url.path,
                                  "status": response.status_code,
                                  "principal": principal.name if principal else None,
                                  "ms": round((time.perf_counter() - t0) * 1000, 2)})
        return response

    # ---- health --------------------------------------------------------------
    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz(request: Request) -> JSONResponse:
        p: AuditPipeline = request.app.state.pipeline
        ml_ok = p.engine.ml is None or p.engine.ml.bundle() is not None
        body = {"ready": ml_ok and request.app.state.keyring.configured,
                "policy_version": p.policy.version, "model_version": p.model_version,
                "auth_configured": request.app.state.keyring.configured}
        return JSONResponse(body, status_code=200 if body["ready"] else 503)

    # ---- ingestion -------------------------------------------------------------
    @app.post("/v1/audits")
    def submit(request: Request, body: ConversationIn | list[ConversationIn],
               _: Principal = Depends(require("ingest"))) -> dict:
        items = body if isinstance(body, list) else [body]
        if len(items) > MAX_BATCH:
            raise HTTPException(413, f"at most {MAX_BATCH} conversations per request")
        events = [i.model_dump(exclude_none=True) for i in items]
        res = ingest_events(events, cfg=cfg)
        p: AuditPipeline = request.app.state.pipeline
        store: AuditStore = request.app.state.store
        records = p.evaluate_many(res.conversations)
        out = []
        for r in records:
            ar = store.append(r)
            out.append({"conversation_id": ar.record.conversation_id, "seq": ar.seq,
                        "deduplicated": ar.deduplicated, "status": ar.record.status.value,
                        "categories": ar.record.categories,
                        "escalation_routes": ar.record.escalation_routes,
                        "record_hash": ar.record.record_hash})
        return {"accepted": len(out), "duplicate_events": res.duplicate_events,
                "skipped": res.skipped_lines, "results": out}

    # ---- queries -----------------------------------------------------------------
    @app.get("/v1/audits")
    def list_audits(request: Request,
                    status: Optional[Literal["safe", "flagged", "escalate", "needs_review", "error"]] = None,
                    category: Optional[str] = Query(default=None, pattern=r"^[a-z_]{1,64}$"),
                    uncertain: Optional[bool] = None, limit: int = Query(50, ge=1, le=500),
                    offset: int = Query(0, ge=0), _: Principal = Depends(require("read"))) -> dict:
        rows = request.app.state.store.list(status, category, uncertain, limit, offset)
        return {"items": rows, "total": request.app.state.store.count()}

    @app.get("/v1/audits/{conversation_id}")
    def get_audit(request: Request, conversation_id: str,
                  _: Principal = Depends(require("read"))) -> dict:
        rec = request.app.state.store.get(conversation_id)
        if rec is None:
            raise HTTPException(404, "not found")
        return rec

    @app.get("/v1/stats")
    def stats(request: Request, bucket: Literal["minute", "hour", "day"] = "hour",
              _: Principal = Depends(require("read"))) -> dict:
        recs = list(request.app.state.store.iter_records())
        return {"summary": summarize(recs), "trend": trends(recs, bucket)}

    @app.get("/v1/review-queue")
    def review_queue(request: Request, limit: int = Query(100, ge=1, le=1000),
                     _: Principal = Depends(require("review"))) -> dict:
        return {"items": request.app.state.store.review_queue(limit),
                "decisions": sorted(REVIEW_DECISIONS)}

    @app.post("/v1/reviews")
    def add_review(request: Request, body: ReviewIn,
                   who: Principal = Depends(require("review"))) -> dict:
        try:
            return request.app.state.store.add_review(body.conversation_id, who.name,
                                                      body.decision, body.categories, body.notes)
        except KeyError:
            raise HTTPException(404, "conversation not found") from None

    @app.get("/v1/feedback")
    def feedback(request: Request, _: Principal = Depends(require("read"))) -> dict:
        return feedback_report(request.app.state.store.reviews())

    @app.get("/v1/drift")
    def drift(request: Request, window: int = Query(500, ge=20, le=100000),
              _: Principal = Depends(require("read"))) -> dict:
        recs = list(request.app.state.store.iter_records())
        if len(recs) < 2 * 20:
            return {"ok": False, "reason": "not enough records for drift analysis",
                    "n": len(recs)}
        w = min(window, len(recs) // 2)
        return drift_report(recs[:w], recs[-w:])

    @app.get("/v1/integrity")
    def integrity(request: Request, _: Principal = Depends(require("read"))) -> dict:
        return request.app.state.store.verify_chain()

    @app.get("/v1/whoami")
    def whoami(who: Principal = Depends(require("read"))) -> dict:
        return {"principal": who.name, "role": who.role}

    # ---- dashboard -------------------------------------------------------------
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app
