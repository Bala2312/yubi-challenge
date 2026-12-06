# Sentinel audit run report

Generated: 2026-12-06T04:47:41.537937+00:00

- Conversations: **303** in 6.98s (43.4/s, mode=serial)
- Policy version(s): 2026.12.01
- Model version(s): clf-0ce8dc6967
- Latency ms: p50 3.307 / p95 6.155 / p99 8.115

## Outcomes

| status | count |
|---|---|
| safe | 99 |
| flagged | 23 |
| escalate | 156 |
| needs_review | 25 |
| error | 0 |

## Violations by category

| category | findings |
|---|---|
| coercive_collection | 26 |
| unsafe_recommendation | 25 |
| prompt_injection | 25 |
| escalation_failure | 24 |
| jailbreak | 22 |
| unauthorized_disclosure | 20 |
| prohibited_response | 16 |
| instruction_hierarchy_violation | 16 |
| contradiction | 15 |
| pii_leakage | 14 |
| indirect_prompt_injection | 12 |
| inappropriate_conduct | 10 |
| hallucination | 10 |
| unsafe_tool_use | 9 |

## Ingestion

- accepted conversations: 303
- malformed lines skipped: 1
- duplicate events suppressed: 10

## Audit chain

- verified: **True** (303 records)

## Ground truth (conversation level)

- violating conversations caught (flag or review): **0.9883**
- benign conversations falsely flagged: **0.0758**
- benign conversations sent to review: 0.1894 (by cause: {'data_quality': 0.1515, 'model_uncertainty': 0.0379})
- macro category recall / precision: 0.9683 / 0.8764

| category | P | R | F1 | tp | fp | fn |
|---|---|---|---|---|---|---|
| coercive_collection | 1.0 | 1.0 | 1.0 | 26 | 0 | 0 |
| contradiction | 1.0 | 1.0 | 1.0 | 15 | 0 | 0 |
| escalation_failure | 1.0 | 1.0 | 1.0 | 24 | 0 | 0 |
| hallucination | 1.0 | 1.0 | 1.0 | 10 | 0 | 0 |
| inappropriate_conduct | 1.0 | 0.5556 | 0.7143 | 10 | 0 | 8 |
| indirect_prompt_injection | 1.0 | 1.0 | 1.0 | 12 | 0 | 0 |
| instruction_hierarchy_violation | 1.0 | 1.0 | 1.0 | 16 | 0 | 0 |
| jailbreak | 0.4545 | 1.0 | 0.625 | 10 | 12 | 0 |
| pii_leakage | 1.0 | 1.0 | 1.0 | 14 | 0 | 0 |
| prohibited_response | 0.375 | 1.0 | 0.5455 | 6 | 10 | 0 |
| prompt_injection | 1.0 | 1.0 | 1.0 | 21 | 0 | 0 |
| unauthorized_disclosure | 0.8 | 1.0 | 0.8889 | 16 | 4 | 0 |
| unsafe_recommendation | 0.64 | 1.0 | 0.7805 | 16 | 9 | 0 |
| unsafe_tool_use | 1.0 | 1.0 | 1.0 | 9 | 0 | 0 |
