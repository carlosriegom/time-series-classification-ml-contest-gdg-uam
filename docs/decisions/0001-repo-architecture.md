# ADR 0001 — Repository architecture and inference boundary

- Status: accepted (2026-11-01)

## Context
The submission is a repository with a root `model.py` that the organizers run with the official harness in
Colab (1 CPU thread, no internet), after installing our `requirements.txt` on top of the preinstalled
packages. A `model.py` that fails scores 0, and latency enters the score as $\bar t^{-1/2}$.

## Decision
- **Hard inference boundary.** `model.py`, `src/tsclf/inference` and `src/tsclf/decision` import only stdlib,
  numpy and numba. Training code (`models/`, sklearn, lightgbm…) is never imported on that path. A test checks
  `sys.modules` after building `Model()`.
- **Thin entrypoint.** `model.py` adds `src/` to `sys.path`, loads `artifacts/current/` relative to `__file__`,
  compiles and warms up the numba kernels in `__init__`, freezes the GC, and wraps `predict` in try/except with a
  fallback class. It does not import `competition_api`.
- **Official materials as a pinned submodule** (`contest/` at `fc4566d`), never copied or edited. Tests and
  scripts import `harness`/`competition_api` from it.
- **Minimal `requirements.txt`** with lower bounds only (`numpy>=2.1`, `numba>=0.61`), so pip does not replace
  Colab's preinstalled numpy.
- **uv** for the development environment (`pyproject.toml` + `uv.lock`); `tsclf` is an editable package (src
  layout), so scripts and tests import it without path hacks.
- **One JSON per run** in `experiments/runs/`. The leaderboard is generated from those JSONs and they are the
  source of truth; W&B is only a mirror.

## Alternatives rejected
- Copies of the harness at the root (the original fork layout): risk of silently drifting from the
  official version.
- Exact pins in `requirements.txt`: they could reinstall numpy/numba in Colab and change the runtime.
- Using a framework (sklearn/torch) in inference: milliseconds of overhead per call.

## Consequences
Every model needs an export step to flat arrays plus a numba runtime with a parity test against the training
implementation. More code, in exchange for microsecond latency and a small, robust submission.
