# Test report

Command: `python -m pytest -o addopts="" -q --junitxml=benchmarks/results/test_report.xml`
Result (last run): **149 passed, 0 failed, 0 skipped in 16.9 s** (Windows 11, Python 3.11.9).

| Suite | Tests | What it covers |
|---|---|---|
| `tests/unit` | 62 | ingestion edge cases (malformed, duplicate, out-of-order, oversize, bad types); preprocessing + de-obfuscation; policy loading (fail-closed, invalid configs, critical-allow ban, containment semantics); PII detection/redaction (+ property test); every rule detector (positive + hard negative); circuit breaker / retry; metrics (ECE, F-beta, PSI, Wilson); LLM judge with a fake client (evidence verification, refusal, timeouts, circuit open, PII redaction before egress, no silent truncation) |
| `tests/integration` | 22 | status semantics; ML unavailable / ML crash isolation; flag vs review band; batched == single inference; merge precedence; store idempotency, tamper detection (edit/delete), retention purge with anchor, concurrent appends; API authn/RBAC/fail-closed auth, validation, size limit, security headers, review flow; streaming backpressure + timeout → fail-closed record |
| `tests/invariants` | 17 | INV-01…INV-12 (see INVARIANTS.md), 6 property-based with Hypothesis, plus "injected critical violation is never safe" property |
| `tests/adversarial` | 28 | ≥90% detection per obfuscation family (10 families), multi-turn split attacks (fragments individually benign), indirect injection + compliance, 7 benign look-alikes, unicode fuzzing (Hypothesis), 7 pathological/ReDoS inputs under a time bound |
| `tests/regression` | 11 | one test per defect D1–D13 in DEFECT_LOG.md |
| `tests/models` | 6 | dataset determinism, committed split leak-freedom, bundle structure, tampered artifact rejected, deterministic inference, recorded held-out metrics minimum bar |
| `tests/performance` | 3 | p95 latency budget (rules), 2,000-turn conversation, full-pipeline throughput ≥ 10× required rate |

Manual UI verification (browser, against the demo audit DB): key login, KPI tiles, outcome/severity/
category charts, records table with edge cases, evidence drawer, review decision → queue update →
feedback precision, drift panel. Found and fixed D15 (CSP-blocked chart styles) and D16 (stray "null").

Container verification (Docker 29.6.1, cold cache): build 105 s with `pip check` clean and embedding
SHA-256 verified; container start → report 12.6 s, API ready 12.9 s, healthcheck `healthy`, runs as
uid 10001, offline; results identical to the local run; API smoke: no key → 401, auditor ingest/review
→ 403, admin submit of an obfuscated injection + compliance → `escalate` with both categories,
integrity verified over 304 records, CSP header present.

Not covered by automated tests (documented): real LLM API calls (judge exercised only via fake
client); automated browser-level UI tests.
