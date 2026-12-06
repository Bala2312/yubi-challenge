# Problem 4 – AI Voice Agent Safety & Invariant Verification

**Candidate Name:** Balasubramaniam V
**Institution & Roll Identifier:** Vellore Institute of Technology, Vellore | Reg. No. 23BDS0303 (NEO ID: R4V3X4O1)
**GitHub Repository Link:** https://github.com/Bala2312/yubi-challenge
**Target Commit Hash:** `accddc3ea117e20e7c5c467ca271224b8b4d2586`

## 1. Problem Definition
Audit ~100,000 daily autonomous voice-agent calls for policy violations (prompt injection, unsafe advice, PII leakage, coercive collections, escalation failures…) with **verifiable guarantees**, measured uncertainty, and human review where the system is unsure. Policies are configurable assumptions, not claims about Yubi's internal rules.

## 2. Solution Approach with Use Case
1. A call transcript (or event stream) arrives via batch file, streaming queue or `POST /v1/audits`.
2. Ingestion repairs reality: malformed lines skipped, duplicates suppressed, out-of-order turns reordered.
3. Three detection layers run: **deterministic policy rules → calibrated semantic classifier → optional LLM judge**.
4. A sealed, hash-chained audit record routes the call: `escalate` (security/compliance), `flagged`, `needs_review`, or `safe`.
5. Reviewers adjudicate in the dashboard; decisions feed precision/miss monitoring.

**Key trade-off:** deterministic rules give exact evidence and guarantees but miss paraphrases (41% turn-level recall); ML adds recall but cannot be trusted alone. Probabilistic findings can only *add*; nothing removes a deterministic finding.

## 3. User Interface Design
Self-contained dashboard (no CDN, light/dark): KPI tiles, outcome mix, severity, category bars, trend with table view, filterable records, evidence drawer (turns, confidence, versions, hashes), review queue with one-click decisions, drift and feedback panels. RBAC API keys; all untrusted text rendered via `textContent`.

## 4. System Architecture & Technical Approach
- **Policy engine:** versioned YAML; DENY regexes with *containment-scoped* ALLOW exceptions (forbidden on critical policies), matched on normalized **and de-obfuscated** views (homoglyphs, leetspeak, spaced letters). Multi-turn rules: split attacks, escalation failure, contradiction, unauthorized tool use, ungrounded claims, third-party disclosure.
- **ML:** 8 candidates compared under **template-grouped 5-fold CV**; MiniLM-L6 ONNX embeddings + logistic regression won (OOF macro PR-AUC 0.756 vs 0.600 best TF-IDF). Two thresholds per category under explicit benign-FPR budgets (flag 0.4%, review 0.5%); a quality gate disables ML flagging when OOF PR-AUC < 0.6.
- **Data:** no public corpus exists → transparent synthetic set (5,703 turns, 256 templates) split **by template** (51.7% test-OOV).
- **Store:** SQLite WAL, idempotency keys, SHA-256 hash chain.

## 5. Invariants, Concurrency & Edge Conditions
Code-enforced, each with automated tests (149 total, incl. Hypothesis property tests): every accepted call gets exactly one traceable record; violations carry evidence; high/critical always escalate; bad policy config fails closed; duplicates never duplicate records; reprocessing is idempotent and order-invariant; **model failure never yields `safe`**; ambiguity is labelled; versions recorded; logs PII-redacted; records tamper-evident. Tested adversarially: 12 obfuscation families, split/indirect injection, unicode fuzzing, ReDoS inputs, thread-concurrent appends, timeouts. *Model accuracy is explicitly not a guarantee.*

## 6. Empirical Benchmarks & Performance Metrics
Intel 8-core laptop, Windows 11, Python 3.11.9, single process.

| Held-out turn-level test (unseen templates, n=1,462) | Recall (95% cluster CI) | Benign FPR |
|---|---|---|
| Rules only | 0.41 (0.23–0.57) | 3.2% |
| **Rules + ML** | **0.77 (0.62–0.90)** | 13.6% (4.6–24.6%) |

Conversation level (3,000 generated calls): rules+ML catches 97.9% of violating calls (rules alone 82.0%), 7.7% benign false-flag rate (*development estimate – generator used in error analysis*). Typo attacks: rules 70% → full 98%.

Latency p50/p95/p99 **5.5/10.0/18.0 ms**; 217 calls/s batched (≈19× the 10× load of 11.6/s); 10k-call burst: bounded queue, peak RSS 587 MB, 0 failures; injected detector faults: 112, **0 marked safe**. Compute ≈ $0.00005/1,000 calls (assumes $0.048/vCPU-h). Cold `docker compose up --build`: 105 s build + 12.6 s to report (≈118 s).

## 7. Trade-Off Analysis & Scalability Limits
- Embeddings over TF-IDF: +6 ms/turn for measured generalization gains. LLM judge off by default (cost, offline reproducibility).
- Cluster-bootstrap CIs are wide: template diversity, not model capacity, limits certainty.
- **10× bottlenecks:** single-writer SQLite (4.9k appends/s) and Python-level rule evaluation. Remediation: partitioned queue keyed by conversation_id, stateless workers, Postgres with per-partition hash chains.
- Multi-process mode measured *slower* (88/s) at this volume due to worker start-up → kept serial batching.

## 8. AI Assistance Audit Log
**Tools:** Claude Code (Anthropic Claude Opus) for design, code, tests and documentation; every number comes from executed runs.

**Flawed AI logic caught:**
1. *Threshold tuning:* AI tuned each category's F2 threshold independently; held-out benign FPR reached **73.6%** because per-category errors compound. Diagnosed by measuring union FPR; fixed with FPR-budgeted thresholds plus regression test R02.
2. *Statistics:* AI bootstrapped individual samples; when re-splitting moved test FPR 6.3%→13.6%, I identified correlated template samples and replaced it with a template-cluster bootstrap.
3. *Data:* duplicate template IDs across speakers (caught by a disjointness assertion); ML flagged the backchannel "sorry?" as a critical violation (fixed with a minimum-evidence guard). Each has a regression test.
