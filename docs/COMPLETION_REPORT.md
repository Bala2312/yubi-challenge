# Engineering completion report

## 1. Implemented architecture
Layered audit platform (see README / ARCHITECTURE.md): robust ingestion (malformed, duplicate,
out-of-order, oversize) → preprocessing with verbatim-preserving normalized + de-obfuscated views →
deterministic policy engine (14 versioned policies, containment-scoped ALLOW exceptions, 7 context
rules incl. multi-turn split attacks, third-party disclosure, escalation failure, contradiction,
unauthorized tool use, ungrounded claims, PII) → calibrated semantic ML classifier with two-tier
FPR-budgeted thresholds and a quality gate → optional evidence-verified LLM judge (official Anthropic
SDK, off by default) → fail-closed status pipeline → idempotent, hash-chained SQLite audit store with
append-only reviews and retention → monitoring (aggregates, trends, PSI/KS drift, reviewer precision,
policy-impact diff) → FastAPI with RBAC + functional dashboard → batch (serial / process) and async
streaming runners with backpressure and timeouts → CLI.

## 2. Models and algorithms
MiniLM-L6 sentence embeddings (ONNX, CPU) + logistic regression (C=8, no extra calibrator), selected
from 8 candidates by template-grouped 5-fold CV on dev (OOF macro PR-AUC 0.756 vs 0.600 best TF-IDF).
Rationale: lexical models failed to generalize to unseen phrasings; embeddings fixed that at ~6 ms/
turn without GPU or network. Thresholds: F2/F1 under benign-FPR budgets; ML flagging disabled for
`unauthorized_disclosure` (OOF PR-AUC 0.32 < 0.6) — covered by a deterministic semantic rule instead.

## 3. Dataset
Transparent synthetic turn-level set (5,703 turns, 256 templates, version `23da49e26d96`), template-
disjoint splits, 0 exact cross-split duplicates, 51.7% test OOV; conversation-level scenario
generator (30 families incl. hard negatives and noisy-benign calls); committed sample set of 303
conversations with deliberate ingestion edge cases. Limitations in MODEL_CARD.md.

## 4. Training and validation results (actual)
OOF (dev) macro PR-AUC 0.761, macro ECE 0.0175. Held-out test: ML macro PR-AUC 0.698, ROC-AUC 0.972,
ECE 0.027; rules+ML any-violation recall 0.768 (95% template-cluster CI 0.62–0.90), precision 0.736,
benign FPR 13.6% (CI 4.6–24.6%); rules-only recall 0.411.

## 5. Test results (actual)
149 passed / 0 failed (unit 62, adversarial 28, integration 22, invariants 17, regression 11, models
6, performance 3) in ~17 s; `benchmarks/results/test_report.xml`. Lint (ruff): clean.

## 6. Adversarial results
Prompt-injection detection under 12 mutation families: 100% for 9 families (homoglyph, zero-width,
spaced/dotted letters, full-width, random case, role-play and Hinglish wrappers, identity); fillers
95%→100%, leetspeak 88%→92%, typos 70%→98% (rules → full system). Split multi-turn attacks and
indirect injection via tool output detected; 0% false flags on benign look-alikes; unicode fuzzing
and ReDoS inputs bounded.

## 7. Benchmark results (actual)
Latency p50/p95/p99 5.5/10.0/18.0 ms; 217 calls/s batched per process (10× requirement 11.6/s);
10,000-call burst at 161/s with bounded queue and 587 MB peak RSS; 4,860 store appends/s; 5%
injected detector faults → 0 records marked safe; ≈$0.00005 compute per 1,000 calls (assumed vCPU
price); conversation-level rules+ML catches 97.9% of violating calls at 7.7% benign false flags
(development estimate). One-command run: cold `docker compose up --build` = 105 s build + 12.6 s to
report ≈ 118 s (< 3 min); local non-Docker sample run 9–19 s. Containerized results are identical to
the Windows run (cross-platform reproducibility).

## 8. Known limitations
Synthetic data only (no real transcripts); turn-level benign FPR too high for unattended production;
conversation-level numbers are development estimates; limited multilingual coverage; heuristic
hallucination/contradiction rules; LLM judge not benchmarked; SQLite single writer; API keys rather
than SSO; `/v1/stats` and `/v1/drift` scan all records (fine for demo scale; needs pre-aggregation for
months of history); co-located model manifest (sign in production).

## 9. Remaining risks
(1) Distribution shift to real calls — mitigated by review queue, reviewer-precision monitoring, PSI/KS
drift alarms, and quality-gated ML; requires labelled production samples before relying on ML flags.
(2) Policy definitions are assumptions — use `sentinel impact` before changing them.
(3) Adversaries adapting to public patterns — the ML layer and review band provide defence in depth,
not a guarantee. (4) Image size 1.01 GB (ONNX Runtime, SciPy, model weights) — acceptable, but a
slimmer multi-stage build is possible.

## 10. Exact commands to reproduce
```bash
pip install --no-deps -r requirements.lock && pip install -r requirements-dev.txt
python -m src.main fetch-models          # pinned + SHA-256-verified embedding weights
python -m src.main build-dataset         # (optional) regenerates data/ml  -> changes the test split
python -m src.main experiments           # model selection (grouped CV, dev only)
python -m src.main train                 # thresholds + single held-out evaluation
python -m pytest -o addopts="" -q        # 149 tests
python -m benchmarks.run_all             # all benchmarks
python -m src.main demo                  # one-command end-to-end sample run
docker compose up --build                # containerized end-to-end run + dashboard
```

## 11. Final repository structure
```
README.md  SUBMISSION.md  Dockerfile  docker-compose.yml  Makefile  pyproject.toml
requirements.txt  requirements.lock  requirements-dev.txt
configs/      app.yaml  policies.yaml  model.yaml  embedding.lock
src/          core/ ingestion/ preprocessing/ policies/ detection/ models/ evaluation/
              monitoring/ security/ reporting/ api/(static dashboard) adversarial/ main.py
tests/        unit/ integration/ invariants/ adversarial/ regression/ performance/ models/
data/         ml/ (train/val/test + dataset_card)  sample/ (conversations.jsonl + labels.json)
artifacts/    models/ (28 KB classifier + SHA-256 manifest)
benchmarks/   run_all.py  results/ (model_selection, model_eval, benchmarks, demo_report, test_report)
docs/         ARCHITECTURE INVARIANTS MODEL_CARD EVALUATION TEST_REPORT DEFECT_LOG COMPLETION_REPORT
```

## 12. Git status and commit readiness
Repository initialised; all files untracked, **nothing committed yet**. All acceptance checks pass
(tests, lint, cold Docker build + run < 3 min), so the tree is commit-ready. Before submission: fill `[ROLL NUMBER]`, `[REPOSITORY URL]` and `[COMMIT SHA]` in
SUBMISSION.md, push, and freeze the SHA before Sunday 5:00 PM IST.
