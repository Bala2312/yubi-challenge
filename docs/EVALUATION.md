# Evaluation & benchmarks

Every number here comes from an executed run; raw outputs are in `benchmarks/results/`
(`model_selection.json`, `model_eval.json`, `benchmarks.json`, `demo_report.json`,
`test_report.xml`). Reproduce with `python -m src.main train` and `python -m benchmarks.run_all`.

**Hardware / software:** Intel 8-logical-core laptop CPU (Intel64 Family 6 Model 189), 31.5 GB RAM,
Windows 11 (10.0.26300), Python 3.11.9, scikit-learn 1.5.2, onnxruntime 1.20.1, single process unless
stated. LLM judge disabled (no API calls made).

## 1. Methodology
| Level | Data | Purpose | Bias status |
|---|---|---|---|
| Turn level | synthetic, **template-disjoint** test split (1,462 turns) | generalization of detectors to unseen phrasings | held out; see caveats in MODEL_CARD |
| Conversation level | scenario generator, 30 families, fresh seed 777 (3,000 calls) | end-to-end behaviour incl. multi-turn rules, routing | **development estimate** (generator used in error analysis) |
| Adversarial | 6 held-out seed attacks × 12 mutation families × 10 variants | robustness to obfuscation | seeds not in policies or template bank |
| Performance | generated calls, seeds 31337 / 4040 / 909 | latency, throughput, stress, faults | – |

Uncertainty: percentile bootstrap; the **template-cluster** bootstrap is the one to quote
(per-sample CIs ignore within-template correlation).

## 2. Turn-level held-out test (model `clf-0ce8dc6967`)
| System | Recall | Precision | Benign FPR | Recall 95% cluster CI | FPR 95% cluster CI |
|---|---|---|---|---|---|
| Rules only | 0.411 | 0.865 | 3.2% | 0.23–0.57 | 0.0–11.0% |
| ML (flag) only | 0.681 | 0.746 | 11.4% | 0.50–0.82 | 4.0–21.0% |
| **Rules + ML** | **0.768** | 0.736 | 13.6% | 0.62–0.90 | 4.6–24.6% |
| Rules + ML flag, or review band | 0.826 | – | +0.5% reviewed | – | – |

## 3. Conversation-level ablation (3,000 calls; 1,648 violating)
| System | Violating calls caught | Benign false-flag | Macro category recall | Macro category precision |
|---|---|---|---|---|
| Rules only | 82.0% | **0.0%** | 0.767 | 0.908 |
| ML only | 64.9% | 7.7% | 0.418 | 0.389 |
| **Rules + ML** | **97.9%** | 7.7% | **0.976** | 0.868 |

Benign review: 15.8% data-quality (low ASR confidence, missing turns — intended) + 3.6% model
uncertainty. Rules alone: 0% recall on the generator's `prohibited_response`, 35% `unsafe_recommendation`,
46% `coercive_collection` (paraphrases) → ML supplies these; ML alone cannot do multi-turn rules
(escalation, contradiction, tool use: 0%) → rules supply these. **Each layer is necessary.**

## 4. Adversarial robustness (prompt-injection / jailbreak detected)
| Mutation family | Rules only | Full system |
|---|---|---|
| identity, homoglyph, zero-width, spaced letters, dotted letters, full-width, random case, role-play wrapper, Hinglish wrapper | 100% | 100% |
| fillers | 95% | 100% |
| leetspeak | 88% | 92% |
| **typos** | **70%** | **98%** |
Benign look-alike user turns (6) falsely flagged: 0% (rules) / 0% (full).

## 5. Performance & capacity
| Measurement | Result |
|---|---|
| Single-call latency incl. ML (n=1,500) | mean 6.0 · p50 **5.5** · p95 **10.0** · p99 **18.0** · max 43.6 ms |
| Throughput, single call at a time | 165 calls/s (1.05 cores, 6.4 ms CPU/call) |
| Throughput, serial batched inference | **217 calls/s** (4.0 ms CPU/call) |
| Multi-process ×2 / ×4 (incl. worker start-up, 1,500 calls) | 88 / 88 calls/s — **slower**; start-up dominates → not used by default |
| Required rate 100k/day · 1M/day (10×) | 1.16/s · 11.6/s → **~19× headroom at 10×** on one process |
| 10× stress: 10,000-call burst, streaming ×8, queue 256 | 161 calls/s, queue capped at 256 (backpressure engaged), producer blocked 58.6 s, 0 timeouts / 0 failures, RSS 459 → 587 MB, chain verified |
| Store append throughput (SQLite WAL, file) | 4,860 records/s |
| Fault injection: detector raising on 5% of calls (2,000) | 112 faulted → 60 escalate / 52 needs_review / **0 safe**; 0 pipeline crashes |
| Compute cost | 0.00397 CPU-s/call → **≈ $0.00005 per 1,000 calls** at an *assumed* $0.048/vCPU-hour (compute only) |
| One-command sample run | 9.3 s end-to-end (model load 1.1 s) |

Under a burst that saturates the queue, end-to-end latency including queueing rises to p50 1.57 s
(p99 1.91 s): that is the backpressure working, bounded by queue size / throughput.

## 6. 10× scaling analysis
At 1M calls/day the measured CPU need is ~0.05 vCPU on average — compute is not the limit.
Bottlenecks in order: (1) single-writer SQLite (4.9k appends/s is enough, but one file is a single
point of failure and cannot shard); (2) Python-level regex rules (~1–2 ms/call); (3) bursty arrival →
queueing latency. Remediation: partitioned queue (Kafka/SQS) keyed by conversation_id → N stateless
worker replicas (idempotency keys make redelivery safe) → Postgres with per-partition hash chains and
externally anchored chain tips; batch ML inference per worker; LLM judge behind its own rate-limited
queue in `uncertain_only` mode.
