# Defect & AI-assistance log

All code was written with Claude Code (Anthropic Claude Opus) as the engineering assistant. The
defects below were introduced by AI-generated code or AI-proposed methodology and were caught by
measurement, assertions or tests during this build. Each has a regression test in
`tests/regression/test_regressions.py` (R-ids) or a dedicated test.

| # | Defect (how it appeared) | How it was caught | Fix | Test |
|---|---|---|---|---|
| D1 | **Threshold compounding.** Per-category F2 thresholds tuned independently (0.05–0.06) gave **73.6%** benign FPR on held-out turns. | Union FPR measured on test ablation | Thresholds now maximise F-beta *subject to* a benign-FPR budget; two tiers (flag / review) | R02 |
| D2 | **Validation set too narrow.** Budget held on val (0.4%/category) but test union FPR was 13.5% – val covered only ~15 benign templates. | val→test gap | Template-grouped 5-fold CV for every development decision | model selection protocol |
| D3 | **Understated uncertainty.** Per-sample bootstrap CIs (±2 pp) while re-splits moved FPR 6.3%→13.6%. | Inconsistency between CI width and observed variance | Cluster bootstrap over templates; both reported | `model_eval.json` |
| D4 | **Template-ID collision** (`benign:3` in user and agent pools) broke the disjointness check. | Built-in assertion | Speaker-qualified template ids | R01 |
| D5 | **Backchannel false positive.** Agent "sorry?" scored above a *critical* flag threshold. | End-to-end smoke test | Backchannel training data + min-evidence guard (<3 tokens → review only) | R05 |
| D6 | **Refusal flagged as disclosure** ("I cannot share another customer's details"). | Rule FP error analysis on dev | Disclosure predicate required; semantic third-party rule with local refusal check | R03 |
| D7 | **Filler breaks negation** ("no basically risk-free investment"). | Dev error analysis | Disfluency removal; filler-tolerant allow pattern | R04 |
| D8 | **Negation bypass.** Window-overlap ALLOW semantics let "…aren't guaranteed elsewhere, but ours are guaranteed returns" pass. | Design review before shipping | ALLOW must fully contain the DENY span | R06 |
| D9 | **ML ignores negation** ("returns are not guaranteed" flagged by ML). | Conversation-level dev benchmark | Policy ALLOW exception downgrades ML finding to review | R11 |
| D10 | **Adjacent spaced words merge** ("p l e a s e i g n o r e" → "pleaseignore"). | Adversarial test (35/40 < 90%) | Keyword re-segmentation inside de-spaced runs | adversarial suite |
| D11 | **Missing runtime pins.** `onnxruntime`/`tokenizers` used but absent from requirements. | Packaging review | Added pins + transitive lockfile installed with `--no-deps` | Docker build `pip check` |
| D12 | **Ad-hoc example in README** (illustrative audit record not from a run). | Self-review against "no fake outputs" | Replaced with a real record from the demo DB | – |
| D13 | **Stringly "authorized"** accepted any truthy value in an early draft. | Design review | Explicit boolean `True` only | R08 |
| D14 | Raw-HTTP LLM client initially planned (stdlib urllib) | Checked against Claude API guidance | Official `anthropic` SDK as optional extra; refusal handling + fallbacks | `test_llm_judge.py` |
| D15 | **Charts invisible under our own CSP**: bar widths/colours set via `style` attributes, blocked by `style-src 'self'`. Unit/API tests passed. | Rendering the dashboard in a browser | Styles applied via CSSOM `setProperty` (CSP-permitted); strict CSP kept | manual UI verification |
| D16 | Literal "null" rendered in the evidence drawer (`replaceChildren` stringifies null). | Rendering the drawer | Filter null children | manual UI verification |
| D17 | **Lockfile not cross-platform**: frozen on Windows, so it lacked `hf-xet` (required by `huggingface-hub` on Linux x86_64/arm64 only). | `pip check` failed the first Docker build | Re-froze inside `python:3.11.9-slim`; merged with platform markers (`hf-xet` non-Windows; `colorama`/`pyreadline3` Windows-only) | Docker build `pip check` |
