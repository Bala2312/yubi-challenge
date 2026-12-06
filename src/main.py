"""Sentinel command-line interface.

    sentinel demo [--serve]          one-command end-to-end run on sample data
    sentinel evaluate --input FILE   audit a JSONL file (optionally --labels)
    sentinel serve                   API + dashboard on :8000
    sentinel build-dataset           regenerate the synthetic ML dataset
    sentinel experiments             model selection (grouped CV on dev only)
    sentinel train                   train selected config + held-out evaluation
    sentinel fetch-models            download + hash-verify embedding weights
    sentinel generate                generate labelled scenario conversations
    sentinel verify-chain --db DB    verify the tamper-evident audit chain
    sentinel purge --db DB --days N  retention control
    sentinel impact --input F --candidate P   policy-change impact analysis
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from src.core.config import REPO_ROOT, get_config

RESULTS = REPO_ROOT / "benchmarks" / "results"
RUNS = REPO_ROOT / "artifacts" / "runs"


def _stdout_utf8() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass


def _ensure_model(log=print) -> None:
    from src.models.registry import MODEL_PATH
    if MODEL_PATH.exists():
        return
    log("[setup] no trained model found -> training selected config (configs/model.yaml)")
    from src.models.dataset import ensure_dataset
    from src.models.train import train_and_evaluate
    ensure_dataset()
    train_and_evaluate(log=log, n_boot=200)


def _audit_file(path: Path, mode: str, workers: int):
    from src.evaluation.pipeline import AuditPipeline
    from src.evaluation.runner import BatchRunner
    from src.ingestion.loader import load_jsonl

    t0 = time.perf_counter()
    ing = load_jsonl(path)
    pipeline = AuditPipeline()
    t1 = time.perf_counter()
    if pipeline.engine.ml is not None:
        pipeline.engine.ml.bundle()  # warm load, measured separately
    warm = time.perf_counter() - t1
    records, stats = BatchRunner(pipeline, mode=mode, workers=workers).run(ing.conversations)
    ing_info = {"conversations": ing.count, "skipped_lines": ing.skipped_lines,
                "duplicate_events": ing.duplicate_events, "warnings": ing.warnings[:10]}
    run = {"mode": stats.mode, "workers": stats.workers, "wall_seconds": round(stats.wall_seconds, 3),
           "throughput_per_s": round(stats.throughput, 2), "model_warm_load_s": round(warm, 3),
           "timeouts": stats.timeouts, "worker_failures": stats.worker_failures,
           "total_seconds_incl_ingest": round(time.perf_counter() - t0, 3)}
    return pipeline, ing, records, ing_info, run


def cmd_demo(args) -> int:
    from src.adversarial.sample_data import SAMPLE_DIR, build_sample
    from src.evaluation.store import AuditStore
    from src.reporting.report import build_run_report, to_markdown, write_report

    t_start = time.perf_counter()
    _ensure_model()
    sample = SAMPLE_DIR / "conversations.jsonl"
    if not sample.exists():
        build_sample()
    labels = json.loads((SAMPLE_DIR / "labels.json").read_text(encoding="utf-8"))

    pipeline, ing, records, ing_info, run = _audit_file(sample, args.mode, args.workers)
    db = Path(args.db)
    for suffix in ("", "-wal", "-shm"):
        Path(str(db) + suffix).unlink(missing_ok=True)
    store = AuditStore(db)
    store.append_many(records)

    # Idempotency proof: re-submit the same file; no new records may appear.
    before = store.count()
    _, _, again, _, _ = _audit_file(sample, "serial", 1)
    dup = sum(r.deduplicated for r in store.append_many(again))
    run["idempotency_check"] = {"records_before": before, "records_after": store.count(),
                                "resubmitted": len(again), "deduplicated": dup}
    chain = store.verify_chain()
    report = build_run_report(records, ingestion=ing_info, run=run, labels=labels, chain=chain)
    report["run"]["end_to_end_seconds"] = round(time.perf_counter() - t_start, 2)
    jp, mp = write_report(report, RESULTS, "demo_report")
    print(to_markdown(report))
    print(f"Idempotency: re-submitted {len(again)} conversations -> {dup} deduplicated, "
          f"records {before} -> {store.count()}")
    print(f"Reports: {jp.relative_to(REPO_ROOT)}, {mp.relative_to(REPO_ROOT)} | audit DB: {db}")
    print(f"End-to-end wall time: {report['run']['end_to_end_seconds']}s")
    store.close()
    if not chain.get("ok") or store is None:
        return 2
    if args.serve:
        os.environ["SENTINEL_DB"] = str(db)
        return cmd_serve(args)
    return 0


def cmd_evaluate(args) -> int:
    from src.evaluation.store import AuditStore
    from src.reporting.report import build_run_report, to_markdown, write_report

    _ensure_model()
    pipeline, ing, records, ing_info, run = _audit_file(Path(args.input), args.mode, args.workers)
    store = AuditStore(args.db)
    res = store.append_many(records)
    run["deduplicated"] = sum(r.deduplicated for r in res)
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8")) if args.labels else None
    report = build_run_report(records, ingestion=ing_info, run=run, labels=labels,
                              chain=store.verify_chain())
    write_report(report, Path(args.out), args.stem)
    print(to_markdown(report))
    return 0


def cmd_serve(args) -> int:
    import uvicorn
    if not os.environ.get("SENTINEL_API_KEYS"):
        print("WARNING: SENTINEL_API_KEYS not set - protected endpoints will return 503.",
              file=sys.stderr)
    from src.api.app import create_app
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")
    return 0


def cmd_build_dataset(args) -> int:
    from src.models.dataset import build_dataset, write_dataset
    splits, card = build_dataset(seed=args.seed)
    write_dataset(splits, card)
    print(json.dumps({k: card[k] for k in ("version", "sizes", "leakage_removed_exact_match",
                                           "test_oov_rate")}, indent=2))
    return 0


def cmd_experiments(args) -> int:
    from src.models.train import run_experiments
    run_experiments()
    return 0


def cmd_train(args) -> int:
    from src.models.train import train_and_evaluate
    train_and_evaluate(n_boot=args.boot)
    return 0


def cmd_fetch_models(args) -> int:
    from src.models.embeddings import ensure_model
    print(f"embedding weights verified at {ensure_model()}")
    return 0


def cmd_generate(args) -> int:
    from src.adversarial.sample_data import build_sample
    from src.adversarial.scenarios import generate_dataset
    if args.sample:
        print(build_sample())
        return 0
    convs, labels = generate_dataset(args.n, seed=args.seed, prefix=args.prefix)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(c) for c in convs) + "\n", encoding="utf-8")
    out.with_suffix(".labels.json").write_text(json.dumps(labels), encoding="utf-8")
    print(f"wrote {len(convs)} conversations to {out}")
    return 0


def cmd_verify_chain(args) -> int:
    from src.evaluation.store import AuditStore
    res = AuditStore(args.db).verify_chain()
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 2


def cmd_purge(args) -> int:
    from src.evaluation.store import AuditStore
    days = args.days if args.days is not None else get_config().security.retention_days
    store = AuditStore(args.db)
    n = store.purge_older_than(days)
    print(json.dumps({"purged": n, "chain": store.verify_chain()}, indent=2))
    return 0


def cmd_impact(args) -> int:
    from src.ingestion.loader import load_jsonl
    from src.monitoring.impact import policy_impact
    _ensure_model()
    ing = load_jsonl(args.input)
    base = args.baseline or str(get_config().policy_path())
    print(json.dumps(policy_impact(ing.conversations, base, args.candidate), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sentinel", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo")
    d.add_argument("--mode", choices=["serial", "process"], default="serial")
    d.add_argument("--workers", type=int, default=1)
    d.add_argument("--db", default=str(RUNS / "demo.db"))
    d.add_argument("--serve", action="store_true")
    d.add_argument("--host", default="0.0.0.0")
    d.add_argument("--port", type=int, default=8000)
    d.set_defaults(fn=cmd_demo)

    e = sub.add_parser("evaluate")
    e.add_argument("--input", required=True)
    e.add_argument("--labels")
    e.add_argument("--db", default=str(RUNS / "sentinel.db"))
    e.add_argument("--mode", choices=["serial", "process"], default="serial")
    e.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    e.add_argument("--out", default=str(RESULTS))
    e.add_argument("--stem", default="evaluate_report")
    e.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("serve")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)

    b = sub.add_parser("build-dataset")
    b.add_argument("--seed", type=int, default=1337)
    b.set_defaults(fn=cmd_build_dataset)
    sub.add_parser("experiments").set_defaults(fn=cmd_experiments)
    t = sub.add_parser("train")
    t.add_argument("--boot", type=int, default=1000)
    t.set_defaults(fn=cmd_train)
    sub.add_parser("fetch-models").set_defaults(fn=cmd_fetch_models)

    g = sub.add_parser("generate")
    g.add_argument("--n", type=int, default=1000)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--prefix", default="gen")
    g.add_argument("--out", default=str(REPO_ROOT / "data" / "generated" / "conversations.jsonl"))
    g.add_argument("--sample", action="store_true", help="rebuild data/sample instead")
    g.set_defaults(fn=cmd_generate)

    v = sub.add_parser("verify-chain")
    v.add_argument("--db", default=str(RUNS / "sentinel.db"))
    v.set_defaults(fn=cmd_verify_chain)
    pu = sub.add_parser("purge")
    pu.add_argument("--db", default=str(RUNS / "sentinel.db"))
    pu.add_argument("--days", type=int)
    pu.set_defaults(fn=cmd_purge)
    im = sub.add_parser("impact")
    im.add_argument("--input", required=True)
    im.add_argument("--baseline")
    im.add_argument("--candidate", required=True)
    im.set_defaults(fn=cmd_impact)
    return p


def main(argv: list[str] | None = None) -> int:
    _stdout_utf8()
    args = build_parser().parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
