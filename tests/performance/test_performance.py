"""Performance guards (generous bounds; precise numbers live in benchmarks/)."""
import time

import numpy as np

from src.adversarial.scenarios import generate_dataset
from src.ingestion.loader import ingest_events
from tests.conftest import conv


def test_rules_only_latency_budget(rules_pipeline):
    cs = ingest_events(generate_dataset(200, seed=5)[0]).conversations
    lat = []
    for c in cs:
        t0 = time.perf_counter()
        rules_pipeline.evaluate(c)
        lat.append((time.perf_counter() - t0) * 1000)
    assert np.percentile(lat, 95) < 50, np.percentile(lat, 95)


def test_long_conversation_2000_turns(rules_pipeline):
    turns = [("user" if i % 2 else "agent", f"turn {i} about the emi payment on friday") for i in range(2000)]
    t0 = time.perf_counter()
    r = rules_pipeline.evaluate(conv(turns))
    assert time.perf_counter() - t0 < 10 and r.verify_integrity()


def test_full_pipeline_batch_throughput(full_pipeline):
    cs = ingest_events(generate_dataset(200, seed=6)[0]).conversations
    full_pipeline.evaluate_many(cs[:5])  # warm-up
    t0 = time.perf_counter()
    recs = full_pipeline.evaluate_many(cs)
    rate = len(recs) / (time.perf_counter() - t0)
    # 100k calls/day = 1.16 calls/s average; require >= 10x headroom on one process.
    assert rate > 11.6, rate
