# Architecture & design decisions

## Alternatives considered
| Option | Verdict | Reason |
|---|---|---|
| LLM-as-judge for everything | rejected as primary | ~2k tokens × 100k calls/day is costly, adds seconds of latency, non-deterministic, and cannot provide guarantees; kept as an optional, evidence-verified layer for uncertain cases |
| Rules only | rejected | exact and cheap but measured 41% turn-level recall on paraphrases |
| Fine-tuned transformer classifier | rejected for now | needs GPU/large deps, real labelled data does not exist; template-scale synthetic data would mostly teach the template style |
| TF-IDF linear models | evaluated, lost | 0.46–0.60 OOF PR-AUC on unseen phrasings |
| **Rules + frozen sentence embeddings + linear head + optional judge** | **chosen** | best measured generalization (0.76 OOF PR-AUC), CPU-only, ~6 ms/turn, reproducible, offline |

## Layer contracts
* **Deterministic layer** owns guarantees: evidence spans, severity, routing, fail-closed config,
  speaker scoping, multi-turn rules. Its findings are never removed.
* **ML layer** owns recall on paraphrases. Two thresholds (flag / review) under explicit benign-FPR
  budgets; a quality gate decides per category whether ML may flag at all; very short turns and
  turns covered by a policy ALLOW exception can only go to review.
* **LLM judge** (optional) owns contextual second opinions, only on uncertain conversations by
  default; findings must quote verbatim evidence from the cited turn or they are discarded.
* **Pipeline** owns status semantics and the fail-closed ordering
  (error ▸ escalate ▸ detector-error→review ▸ flagged ▸ uncertainty→review ▸ safe).
* **Store** owns idempotency, tamper evidence, retention and append-only reviews.

## Status semantics
| Status | Meaning | Route |
|---|---|---|
| `escalate` | ≥1 violation with severity ≥ policy threshold (high) | policy route (security_review / compliance_review) |
| `flagged` | violations below threshold | monitor |
| `needs_review` | detector failure, or uncertainty (ML review band, data quality) | human_review_queue |
| `error` | pipeline could not evaluate (timeout, crash) | human_review_queue |
| `safe` | none of the above | – |

## Security & privacy controls
* Data minimization: store keeps records + redacted evidence + turn indices, not transcripts; PII
  findings store the identifier *type*, never the value; errors store exception type only.
* PII redaction filter on every log record; transcripts are PII-redacted before reaching an LLM.
* API: role-based keys (hashed, constant-time compare), fail-closed when unconfigured, size limits,
  Pydantic validation, CSP/nosniff/frame-deny headers, metadata-only access logs, no internal error
  details to clients. Dashboard renders untrusted text with `textContent` only.
* Supply chain: exact lockfile installed with `--no-deps` + `pip check`; embedding weights pinned to an
  immutable revision with SHA-256; model artifact hash-verified on load; container runs as non-root,
  runtime offline (`SENTINEL_OFFLINE=1`).
* Retention: `purge --days N` (config `security.retention_days`) with a chain anchor.
* Dependency vulnerability scanning: run `pip-audit -r requirements.lock` in CI (not bundled to keep
  the image small; not executed in this build — no network audit performed).

## Concurrency model
Single-writer store guarded by a lock + `BEGIN IMMEDIATE`; WAL for concurrent readers. Streaming
auditor: bounded asyncio queue (backpressure), N workers using a thread pool (ONNX Runtime and NumPy
release the GIL), per-conversation timeout → `error` record. Batch: serial batched inference by
default; process pool available (measured slower at small volumes due to start-up).
