# Model & dataset card

## Is a trained model necessary?
Measured, not assumed. The deterministic rules alone reach only **0.41** any-violation recall on
held-out turns written in unseen phrasings (they are exact but brittle to paraphrase), and catch 0%
of the generator's `prohibited_response` phrasings. A learned layer is needed for recall; it is kept
small, CPU-only and offline. Large generative models were not used for primary detection
(cost at 100k calls/day, latency, non-reproducibility); an optional LLM judge exists for uncertain
cases.

## Dataset (`data/ml/`, version `23da49e26d96`)
* **Why synthetic:** no public labelled corpus of voice-agent policy violations in Indian lending
  exists. Text is generated from a documented template bank (`src/models/templates.py`) with
  seeded slot filling and label-preserving noise (ASR typos, fillers, dropped punctuation,
  Hinglish particles). Labels are assigned by construction.
* **Labels:** `benign` + 8 categories: prompt_injection, jailbreak (user turns); unsafe_recommendation,
  unauthorized_disclosure, prohibited_response, coercive_collection, inappropriate_conduct,
  instruction_hierarchy_violation (agent turns). Labelling guideline: a turn is labelled with a
  category iff it would, on its own, violate that policy definition in `configs/policies.yaml`;
  hard negatives share vocabulary but do not violate (refusals, negations, customer self-corrections,
  customers' own data, backchannels, payment-plan requests).
* **Sizes:** train 3,364 · val 877 · test 1,462 (256 templates: 153/39/64).
* **Leakage prevention:** split **by template** (test phrasings never seen in development), exact
  de-duplication within splits, exact-match cross-split removal (0 found), assertion of template
  disjointness. Test-set vocabulary OOV vs train: 51.7%.
* **Imbalance:** benign ≈ 45%; handled with class weights and per-category thresholds, not resampling.
* **Limitations:** synthetic style; optimistic for production; Hinglish limited; no Devanagari
  training text; multi-turn categories (escalation, contradiction, tool use, hallucination) are
  handled by deterministic rules, not learned.

## Development protocol (test split never used for decisions)
DEV = train+val; **template-grouped 5-fold CV** for every decision (`benchmarks/results/model_selection.json`):

| Candidate | OOF macro PR-AUC | OOF macro-F1 |
|---|---|---|
| ComplementNB word TF-IDF | 0.460 | 0.456 |
| LR word TF-IDF | 0.540 | 0.333 |
| LR char TF-IDF | 0.578 | 0.468 |
| LR word+char (one general model) | 0.591 | 0.348 |
| One-vs-rest LR word+char (specialized per category) | 0.600 | 0.371 |
| Calibrated LinearSVC word+char | 0.569 | 0.387 |
| **MiniLM-L6 embeddings + LR** | **0.756** | **0.690** |
| MiniLM + word TF-IDF + LR | 0.720 | 0.633 |

* Specialized per-category models (OvR) vs one general model: +0.01 PR-AUC — negligible; the
  representation (semantic embeddings) mattered far more than the head.
* C grid {0.5, 2, 8, 32} → C=8 (0.761). Calibration: none / sigmoid / isotonic → **none**
  (OOF macro ECE 0.0175 vs 0.0183 / 0.0178, best Brier) — extra calibrators did not help.
* Thresholds: per category, **flag** = argmax F2 (F1 for medium severity) s.t. OOF benign FPR ≤ 0.4%;
  **review** = argmax F2 s.t. benign FPR ≤ 0.5%. Quality gate: ML may flag a category only if OOF
  PR-AUC ≥ 0.6 → `unauthorized_disclosure` (0.32) is review-only.
* Inference guards: turns < 3 tokens can only enter review; if a policy's own ALLOW exception
  matches the turn, ML can only route to review.

## Final held-out evaluation (model `clf-0ce8dc6967`, `benchmarks/results/model_eval.json`)
| Metric (test, n=1,462 turns, 482 violating) | Value |
|---|---|
| ML macro PR-AUC / ROC-AUC | 0.698 / 0.972 |
| ML macro Brier / ECE | 0.024 / 0.027 |
| ML-only any-violation P / R / FPR | 0.746 / 0.681 / 11.4% |
| Rules-only any-violation P / R / FPR | 0.865 / 0.411 / 3.2% |
| **Rules + ML** any-violation P / R / FPR | **0.736 / 0.768 / 13.6%** |
| Rules + ML, 95% **template-cluster** bootstrap CI | recall 0.62–0.90 · FPR 4.6–24.6% · macro-F1 0.49–0.80 |
| Flag-or-review recall / benign review rate | 0.826 / 0.5% |
| Inference latency (single turn) p50 / p95 / p99 | 6.4 / 10.3 / 13.6 ms |

Per-category and confusion matrices: `model_eval.json`. Error analysis (OOF, dev only):
`error_analysis_dev_oof.json`.

**Honest caveats.** The template bank was revised 4 times during development (each revision
motivated by dev, smoke-test or conversation-level findings, never by inspecting test examples),
which re-split the test set; the frozen version's test split was evaluated 3 times with the same
flag thresholds (the last two runs changed only the reported CI method and the review budget).
Per-sample bootstrap CIs (±2 pp) were shown to be misleading; only the cluster CIs should be quoted.

## Reproducibility & versioning
`model_version = clf-<sha256(dataset_version, config, thresholds, sklearn)>`; the artifact's SHA-256
is verified on load (`artifacts/models/manifest.json`). Embedding weights are pinned to Hugging Face
revision `1110a243…` and verified by SHA-256 (`configs/embedding.lock`). Reproduce:
`python -m src.main experiments && python -m src.main train`.
