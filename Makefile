# Sentinel - common tasks. `make run` is the single-command end-to-end path.
PY ?= python
.PHONY: run demo install install-dev fetch-models test test-fast bench bench-quick \
        dataset experiments train serve lint clean verify

run:            ## Build image, audit sample data end-to-end, serve dashboard on :8000
	docker compose up --build

demo:           ## Same end-to-end audit without Docker (local venv)
	$(PY) -m src.main demo

install:
	$(PY) -m pip install --no-deps -r requirements.lock && $(PY) -m pip check
install-dev: install
	$(PY) -m pip install -r requirements-dev.txt

fetch-models:   ## Download + SHA-256 verify pinned embedding weights
	$(PY) -m src.main fetch-models

test:           ## Full suite (unit, integration, invariants, adversarial, regression, perf, model)
	$(PY) -m pytest -o addopts="" -q --junitxml=benchmarks/results/test_report.xml
test-fast:
	$(PY) -m pytest -q tests/unit tests/invariants tests/regression

bench:          ## Full benchmark suite (real runs) -> benchmarks/results/benchmarks.json
	$(PY) -m benchmarks.run_all
bench-quick:
	$(PY) -m benchmarks.run_all --quick

dataset:        ## Regenerate the synthetic ML dataset (changes the test split!)
	$(PY) -m src.main build-dataset
experiments:    ## Model selection via grouped CV on dev only -> configs/model.yaml
	$(PY) -m src.main experiments
train:          ## Train selected config, tune thresholds, single held-out evaluation
	$(PY) -m src.main train

serve:
	$(PY) -m src.main serve

verify:         ## Verify the demo audit chain
	$(PY) -m src.main verify-chain --db artifacts/runs/demo.db

lint:
	$(PY) -m ruff check src tests benchmarks

clean:
	rm -rf artifacts/runs .pytest_cache .hypothesis
