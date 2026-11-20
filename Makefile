# Task runner (macOS / Linux). Every Python command runs in the uv environment.
unexport VIRTUAL_ENV  # avoid uv warnings when a conda/venv shell is active

MODEL  ?= model.py
SRC    ?= data/val_shifted.npz
BUDGET ?= 10
RUNS   ?= 1
ID     ?=
PY     := uv run python

.PHONY: help setup data eda test test-all lint format eval bench bench-suite model-factor harness leaderboard figures docs-figures submit-check

help:
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

setup: ## uv sync --all-extras + pre-commit install + contest submodule
	uv sync --all-extras
	uv run pre-commit install
	git submodule update --init

data: ## download train/test_demo (hash-checked) and build the fixed splits (seed 0)
	$(PY) scripts/download_data.py
	$(PY) scripts/make_splits.py
	$(PY) scripts/make_val_shifted.py --config configs/shift_v1.yaml  # shift v1 (exp 20261110-shift-v1)

eda: ## re-execute the EDA notebook and save its outputs (~4 min)
	$(PY) scripts/run_notebook.py notebooks/01_eda_data_and_shift.ipynb

test: ## fast tests (< 60 s)
	uv run pytest -m fast -q

test-all: ## all tests, including slow
	uv run pytest -q

lint: ## ruff format --check + ruff check
	uv run ruff format --check .
	uv run ruff check .

format: ## apply ruff format and autofixes
	uv run ruff format .
	uv run ruff check --fix .

eval: ## score_hat on val_shifted/val + latency (FINAL=1 adds test_demo; ID=<run> registers)
	$(PY) scripts/evaluate.py --model $(MODEL) $(if $(ID),--register $(ID)) $(if $(FINAL),--final)

bench: ## predict latency of MODEL: mean, p50, p99, max (20k calls)
	$(PY) scripts/bench_latency.py --model $(MODEL) --n 20000

bench-suite: ## reference latency suite (for the local -> Colab factor)
	$(PY) scripts/bench_latency.py --suite   # -> experiments/latency_reference/local_<machine>.json

model-factor: ## local -> Colab factor of THIS machine for model.py (idle machine; commit the JSON)
	$(PY) scripts/model_factor.py

harness: ## official harness: MODEL, SRC (npz), BUDGET (s), RUNS
	$(PY) contest/harness.py evaluate --model $(MODEL) --source file:$(SRC) --runs $(RUNS) \
		--set time_budget_s=$(BUDGET) --out results/harness
	$(PY) scripts/check_harness_results.py results/harness

leaderboard: ## regenerate experiments/leaderboard.md and experiments/figs/leaderboard.png
	$(PY) scripts/make_leaderboard.py

figures: ## redraw experiments/figs/<id>.png of every registered run (or IDS="a b") + leaderboard
	$(PY) scripts/plot_run.py $(IDS)

docs-figures: ## redraw the README figures in docs/figures/ (EDA ones from the executed notebook)
	$(PY) scripts/make_figures.py --eda

submit-check: ## clean clone + fresh venv with only requirements.txt + harness on test_demo
	bash scripts/submit_check.sh
