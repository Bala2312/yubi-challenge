import asyncio
import time

from src.core.models import SafetyStatus
from src.evaluation.runner import BatchRunner, StreamingAuditor
from src.evaluation.store import AuditStore
from tests.conftest import conv


def convs(n):
    return [conv([("user", f"hi {i}"), ("agent", "Your EMI is due on Friday.")], cid=f"r-{i}")
            for i in range(n)]


def test_streaming_backpressure_processes_everything(rules_pipeline):
    store = AuditStore()

    async def go():
        aud = StreamingAuditor(rules_pipeline, store, workers=3, queue_max=4)
        await aud.start()
        for c in convs(60):
            await aud.submit(c)
        await aud.drain()
        return aud.metrics
    m = asyncio.run(go())
    assert m.processed == 60 and store.count() == 60 and m.max_queue_depth <= 4
    assert store.verify_chain()["ok"]


class SlowPipeline:
    """Delegates to a real pipeline but hangs on one conversation."""

    def __init__(self, inner, slow_id):
        self.inner, self.slow_id = inner, slow_id

    def evaluate(self, c):
        if c.conversation_id == self.slow_id:
            time.sleep(1.0)
        return self.inner.evaluate(c)

    def error_record(self, c, reason):
        return self.inner.error_record(c, reason)


def test_streaming_timeout_yields_fail_closed_record(rules_pipeline):
    store = AuditStore()

    async def go():
        aud = StreamingAuditor(SlowPipeline(rules_pipeline, "r-1"), store, workers=2, timeout_s=0.2)
        await aud.start()
        for c in convs(3):
            await aud.submit(c)
        await aud.drain()
        return aud.metrics
    m = asyncio.run(go())
    rec = store.get("r-1")
    assert m.timeouts == 1 and rec["status"] == SafetyStatus.ERROR.value and "timeout" in rec["errors"]
    assert rec["escalation_status"] == "review_queued"


def test_batch_serial_runner(rules_pipeline):
    recs, stats = BatchRunner(rules_pipeline, mode="serial").run(convs(10))
    assert len(recs) == 10 and stats.throughput > 0
