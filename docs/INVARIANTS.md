# System invariants

**Deterministic guarantees** are enforced by code paths that do not depend on any model and are
verified by automated tests in `tests/invariants/test_invariants.py` (several property-based with
Hypothesis). **Probabilistic quality** (how many violations the ML layer catches) is *not* an
invariant; it is measured in `docs/EVALUATION.md`.

| ID | Invariant | Enforced by | Test |
|---|---|---|---|
| INV-01 | Every accepted conversation yields exactly one traceable, sealed record — even if evaluation crashes (status `error`). | `AuditPipeline.evaluate` catch-all → `_seal`; `error_record` for timeouts | `test_INV01_*` (property) |
| INV-02 | Every violation carries evidence, a rationale and turn indices that exist in the conversation. | `Violation` construction in every detector; LLM evidence verification | `test_INV02_*` (property) |
| INV-03 | Severity ≥ escalation threshold ⇒ status `escalate` with ≥1 configured route. | `_seal` status order; `PolicyEngine.escalation_for` | `test_INV03_*`, injected-critical property test |
| INV-04 | Missing/invalid policy config never silently disables checks (fail closed). | `load_policies` raises `PolicyConfigError`; pipeline construction fails | `test_INV04_*`, `test_policy_engine.py` |
| INV-05 | Duplicate events/submissions never create duplicate audit records. | `DedupeIndex`; UNIQUE idempotency key in store | `test_INV05_*`, `test_store.py`, API test |
| INV-06 | Re-processing the same input under the same versions gives the same decision. | deterministic pipeline; `decision_fingerprint()` | `test_INV06_*` (property) |
| INV-07 | A model failure never becomes a `safe` verdict. | ML/LLM errors recorded → `needs_review`; per-detector fault isolation | `test_INV07_*`, fault-injection benchmark (112 faults, 0 safe) |
| INV-08 | Unknown/ambiguous cases are identifiable (empty call, turn gaps, low ASR confidence, unknown speaker, ML review band). | `ingestion_uncertainty`, detector uncertainty → `needs_review` + reasons | `test_INV08_*` |
| INV-09 | Every decision records policy and model versions. | `AuditRecord.policy_version/model_version`, per-violation versions | `test_INV09_*` |
| INV-10 | Sensitive data does not leak into logs. | `RedactingFilter` on all Sentinel loggers; PII evidence stores type only; errors store exception type only | `test_INV10_*`, `test_pii.py` property test |
| INV-11 | Audit records are tamper-evident (content + order). | record SHA-256 seal + store hash chain; `verify_chain()` | `test_INV11_*`, `test_store.py` tamper tests |
| INV-12 | Results are reproducible and independent of event arrival order. | sorted turn reconstruction; deterministic models; fixed ONNX threads | `test_INV12_*` (property, random shuffles) |

Additional safety properties:
* ALLOW exceptions cannot be configured on critical policies (loader rejects them).
* An ALLOW exception only excuses a denial it fully **contains** (no "negation elsewhere" bypass).
* Tool authorization must be an explicit boolean `true` (strings like `"yes"` are rejected).
* ML findings can never remove or downgrade a deterministic finding (merge precedence).

What is **not** guaranteed: detection recall/precision of any probabilistic layer; correctness of
policy definitions themselves (they are configurable assumptions); integrity if an attacker can
rewrite both the database and the chain from genesis (anchor the tip externally in production).
