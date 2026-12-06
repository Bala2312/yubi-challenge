"""Execution runners.

BatchRunner     Offline batch audits. ``serial`` (one process, batched ML
                inference) or ``process`` (ProcessPoolExecutor; each worker
                builds its own pipeline once; conversations are shipped in
                chunks to amortize IPC and keep ML inference batched).
                Per-chunk timeout -> fail-closed ERROR records for that chunk.

StreamingAuditor  Continuous auditing. Producers ``await submit(conv)`` into a
                bounded asyncio.Queue (backpressure: producers block when the
                queue is full instead of growing memory without bound). N
                workers evaluate in a thread pool with a per-conversation
                timeout and append to the store. Exposes live metrics.

Horizontal scale-out (documented, not simulated): the pipeline is stateless
apart from the store, so N runner replicas can consume a partitioned queue
(Kafka/SQS) keyed by conversation_id; idempotency keys make redelivery safe.
"""
from __future__ import annotations

import asyncio
import os
import time
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FutTimeout
from dataclasses import dataclass, field
from typing import Optional, Sequence

from src.core.models import AuditRecord, Conversation

from .pipeline import AuditPipeline
from .store import AuditStore

# ----------------------------------------------------------------------------
# Batch
# ----------------------------------------------------------------------------
_WORKER_PIPELINE: Optional[AuditPipeline] = None


def _worker_init(onnx_threads: int) -> None:
    global _WORKER_PIPELINE
    os.environ["SENTINEL_ONNX_THREADS"] = str(onnx_threads)
    _WORKER_PIPELINE = AuditPipeline()
    _WORKER_PIPELINE.engine.ml.bundle() if _WORKER_PIPELINE.engine.ml else None  # warm load


def _worker_eval(payload: list[str]) -> list[str]:
    assert _WORKER_PIPELINE is not None
    convs = [Conversation.model_validate_json(p) for p in payload]
    return [r.model_dump_json() for r in _WORKER_PIPELINE.evaluate_many(convs)]


@dataclass
class BatchStats:
    conversations: int = 0
    wall_seconds: float = 0.0
    timeouts: int = 0
    worker_failures: int = 0
    mode: str = "serial"
    workers: int = 1

    @property
    def throughput(self) -> float:
        return self.conversations / self.wall_seconds if self.wall_seconds else 0.0


class BatchRunner:
    def __init__(self, pipeline: AuditPipeline, mode: str = "serial", workers: int = 1,
                 chunk_size: int = 64, chunk_timeout_s: float = 120.0,
                 onnx_threads: int = 1) -> None:
        if mode not in {"serial", "process"}:
            raise ValueError("mode must be 'serial' or 'process'")
        self.pipeline = pipeline
        self.mode = mode
        self.workers = max(1, workers)
        self.chunk_size = max(1, chunk_size)
        self.chunk_timeout_s = chunk_timeout_s
        self.onnx_threads = onnx_threads

    def run(self, convs: Sequence[Conversation]) -> tuple[list[AuditRecord], BatchStats]:
        stats = BatchStats(conversations=len(convs), mode=self.mode, workers=self.workers)
        t0 = time.perf_counter()
        if self.mode == "serial" or len(convs) <= self.chunk_size:
            out: list[AuditRecord] = []
            for i in range(0, len(convs), 256):
                out.extend(self.pipeline.evaluate_many(convs[i:i + 256]))
        else:
            out = self._run_process(convs, stats)
        stats.wall_seconds = time.perf_counter() - t0
        return out, stats

    def _run_process(self, convs: Sequence[Conversation], stats: BatchStats) -> list[AuditRecord]:
        chunks = [convs[i:i + self.chunk_size] for i in range(0, len(convs), self.chunk_size)]
        results: list[Optional[list[AuditRecord]]] = [None] * len(chunks)
        with ProcessPoolExecutor(max_workers=self.workers, initializer=_worker_init,
                                 initargs=(self.onnx_threads,)) as ex:
            futs = [ex.submit(_worker_eval, [c.model_dump_json() for c in ch]) for ch in chunks]
            for i, (ch, fut) in enumerate(zip(chunks, futs)):
                try:
                    results[i] = [AuditRecord.model_validate_json(s)
                                  for s in fut.result(timeout=self.chunk_timeout_s)]
                except FutTimeout:
                    stats.timeouts += 1
                    results[i] = [self.pipeline.error_record(c, "timeout") for c in ch]
                except Exception as exc:  # noqa: BLE001 - worker crash is isolated
                    stats.worker_failures += 1
                    results[i] = [self.pipeline.error_record(c, f"worker: {type(exc).__name__}")
                                  for c in ch]
        return [r for chunk in results for r in (chunk or [])]


# ----------------------------------------------------------------------------
# Streaming
# ----------------------------------------------------------------------------
@dataclass
class StreamMetrics:
    submitted: int = 0
    processed: int = 0
    timeouts: int = 0
    failures: int = 0
    duplicates: int = 0
    max_queue_depth: int = 0
    producer_blocked_s: float = 0.0
    latencies_ms: list[float] = field(default_factory=list)


class StreamingAuditor:
    def __init__(self, pipeline: AuditPipeline, store: AuditStore, workers: int = 4,
                 queue_max: int = 1000, timeout_s: float = 30.0) -> None:
        self.pipeline = pipeline
        self.store = store
        self.workers = max(1, workers)
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=max(1, queue_max))
        self.timeout_s = timeout_s
        self.metrics = StreamMetrics()
        self._tasks: list[asyncio.Task] = []

    async def start(self) -> None:
        self._tasks = [asyncio.create_task(self._worker()) for _ in range(self.workers)]

    async def submit(self, conv: Conversation) -> None:
        t0 = time.perf_counter()
        await self.queue.put((conv, time.perf_counter()))  # blocks when full = backpressure
        self.metrics.producer_blocked_s += time.perf_counter() - t0
        self.metrics.submitted += 1
        self.metrics.max_queue_depth = max(self.metrics.max_queue_depth, self.queue.qsize())

    async def _worker(self) -> None:
        while True:
            conv, enq = await self.queue.get()
            try:
                try:
                    rec = await asyncio.wait_for(asyncio.to_thread(self.pipeline.evaluate, conv),
                                                 timeout=self.timeout_s)
                except asyncio.TimeoutError:
                    self.metrics.timeouts += 1
                    rec = self.pipeline.error_record(conv, "timeout")
                except Exception as exc:  # noqa: BLE001
                    self.metrics.failures += 1
                    rec = self.pipeline.error_record(conv, f"worker: {type(exc).__name__}")
                res = await asyncio.to_thread(self.store.append, rec)
                if res.deduplicated:
                    self.metrics.duplicates += 1
                self.metrics.processed += 1
                self.metrics.latencies_ms.append((time.perf_counter() - enq) * 1000)
            finally:
                self.queue.task_done()

    async def drain(self) -> None:
        await self.queue.join()
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []
