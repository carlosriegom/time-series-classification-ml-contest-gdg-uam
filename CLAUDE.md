# CLAUDE.md — Time-series classification under a latency budget (GDG on Campus UAM ML Contest 2026)

Project guide for Claude Code, the development tool used by the authors (José Carlos Riego and Alberto
Lara García). Answer the user in their language; code, docstrings, commits, PRs, README and model cards
in **English**.

The contest is over: the delivered model (B5, `artifacts/current/`) won **1st place** (official score
203.9, or 269.0 once the organizers lifted the wall-clock cap; accuracy 85 %, 31 µs per sample). `score_hat`
had predicted ≈ 340 at 21 µs: the quality estimate held (accuracy 86.3 % on `val_shifted`), while the higher
latency and the wall-clock cap explain the gap (README §7). These are the rules the project was built with;
they still apply to any further work. History: `EXPERIMENTS.md` (one line per experiment) and `experiments/`.

## 1. Mission and success criterion

- Single objective: maximise the **official Score, mean of 3 runs**, executed in **Google Colab (CPU,
  1 thread)** with the official harness. Accuracy, F1 or model elegance are instrumental, never the goal.
- Contest constraint: there was no second chance. A `model.py` that fails is worth 0, so `main` always held
  a deliverable that passed `make submit-check` (tags `*-deliverable` in the development repository).

## 2. Contest rules (source of truth: `contest/README.md` and `EVAL_CONFIG` in `contest/harness.py`)

- Input: `x.series` float32 `(4, 256)`, read-only, may contain NaN. `x.meta` = `{sample_rate, group, level}`.
  Output: `int` in 0..7 or `ABSTAIN = -1`. An exception, a wrong type or a timeout is a wrong answer.
- Phases per run (fresh process): setup `Model()` ≤ 120 s (not timed) → warmup ≤ 100 samples or 5 s
  (not scored; a call > 2 s restarts the model) → scored phase until 60 s accumulated **inside `predict`**.
  A call > 0.5 s = error; > 0.75 s = the run ends. Safety caps per run: 10 M samples or 30 minutes of
  wall-clock time.
- `OMP/MKL/OPENBLAS_NUM_THREADS=1`, no internet, no useful GPU. RNGs seeded per run.
- Submission: a repo with `model.py` at the root (`class Model`), weights and a `requirements.txt` with what
  inference uses. Paths always relative to `__file__`. Files > 100 MB → Git LFS (we prefer KB artifacts).
- The test **differs from train in noise, ranges and class balance**. `data/test_demo.npz` (400 samples) is
  drawn like the test. The official baseline (generic features + sklearn GBM) gets ≈ 0.41 test accuracy.

## 3. Score maths (details, derivations and reference code: skill `scoring-theory`)

With $a_k=c_k/n_k$ (recall of class $k$), $e_k=w_k/n_k$, $\lambda=0.33$, $\varepsilon=0.01$:

$$T_k=\max\!\Big(\varepsilon,\ \sqrt{n_k}\,(a_k-\lambda e_k)\,a_k^{2}\Big),\qquad
\text{Score}=\Big(\prod_{k=0}^{7}T_k\Big)^{1/8}\;\approx\;\sqrt{\frac{60}{8\,\bar t}}\;Q,\quad
Q=\Big(\prod_k (a_k-\lambda e_k)\,a_k^{2}\Big)^{1/8}$$

Consequences that govern ALL decisions:

1. **Score $\propto \bar t^{-1/2}$** ($\bar t$ = mean latency of `predict`). 4× faster = 2× Score.
   A 20 µs model with 70 % accuracy ($\approx 180$) beats a perfect 1 ms one ($\approx 87$).
   The gain saturates when $N$ hits the 30-min wall-clock cap (in Colab, below ≈ 15 µs of harness latency;
   `experiments/speed_of_light.json`).
2. **Quality $Q$**: accuracy counts almost cubed. Exchange rate at $a\approx 0.8$: +1 pp of recall in every
   class $\approx$ −8 % latency.
3. A class with $a_k\lesssim 0.25$ (without abstaining) falls to $\varepsilon$ and multiplies the Score by
   $\approx 0.3$. We optimise the **worst class**, not the mean.
4. $a_k$ is a **recall** (not a precision, although the contest README calls it so): an error only penalises
   the term of the true class. False positives towards a class do not penalise it.
5. The optimal decision rule is **invariant to the test prior**: use uniform-prior posteriors $u_k(x)$
   weighted by $W_k=\dfrac{1+\lambda}{a_k-\lambda e_k}+\dfrac{2}{a_k}$, i.e.
   $\hat y=\arg\max_j\,u_j W_j$ $\Rightarrow$ post-processing with per-class biases (≈ 0 inference cost).
   Abstaining almost never pays (threshold ≈ 0.10–0.18 < 1/8).
6. With $N\ge 10^5$ the run-to-run variance is negligible: the expected Score is computed **analytically**
   from the per-class rates and $\bar t$. The real uncertainty is in the shift and in Colab's latency.

## 4. Repository architecture

```
model.py            # official entrypoint. Thin: loads artifacts/current, compiles and warms numba, delegates to src/tsclf/inference
requirements.txt    # ONLY inference deps (numpy, numba), lower bounds and NO exact pins (see §5b)
artifacts/current/  # delivered artifact (flat .npz arrays + config.json + MODEL_CARD.md); v2_v7e/ (its base) and v1/ kept
src/tsclf/
  data/             # IO, splits, shift transformations and augmentations
  features/         # features: numpy reference + numba kernels (v2 = generated from a specification; v0/v1 = base layers)
  models/           # training-side models (MiniRocket reference). NEVER imported at inference
  inference/        # pure numba runtime: the only thing model.py imports
  decision/         # calibration + score-optimal decision policy
  metrics/          # exact replica of the official Score, score_hat estimator, bootstrap
  alt/              # training side of track B: the dev selection set (devset.py)
  eda/              # EDA functions (loading, cleaning, statistics, comparisons, plots). Training side only
  report/           # run, leaderboard, comparison and training figures (matplotlib). Training side only
scripts/            # CLIs: download_data, make_splits, make_val_shifted, train_v1, train_v2, alt_distill, evaluate,
                    # compare, bench_latency, cold_bench, model_factor, colab_factor, pull_colab_results,
                    # register_run, make_figures, submit_check
configs/            # YAML/JSON per model (shift model v1, v1, V7e and the distillation teachers)
tests/              # pytest with markers `fast` (< 60 s in total), `slow` and `robustness`
notebooks/          # 01_eda_data_and_shift.ipynb (report: keeps its outputs) and colab_eval.ipynb
experiments/        # runs/<id>.json (one file per run), prereg/<id>.md, dev/, colab/, leaderboard.md (generated)
docs/               # decisions/ (ADRs), research/ (signal-hunt notes), figures/ (README figures)
baselines/          # reference models: official baseline (.pkl gitignored), v1_ref, latency probe
contest/            # git submodule with the official materials. READ ONLY
data/               # gitignored: train_100k.npz, test_demo.npz, splits, feature cache
```

Hard boundary: `model.py` + `src/tsclf/inference` + `src/tsclf/decision` import only stdlib, numpy and numba.
No torch, sklearn, lightgbm, pandas or wandb on the inference path. Training extras in `pyproject.toml`
(`[train]`, `[dev]`, group `distill`).

## 5. Commands

```
make setup        # uv sync --all-extras + pre-commit install + git submodule update --init
make data         # downloads train/test_demo and builds the fixed splits (seed 0)
make test         # pytest -m fast ;  make test-all  # includes slow
make eda          # re-executes notebooks/01_eda_data_and_shift.ipynb and saves its outputs (~4 min)
make lint         # ruff format --check + ruff check
make eval MODEL=model.py           # score_hat on val_shifted + val + latency (bench × f_harness × f_Colab); FINAL=1 adds test_demo
make eval MODEL=model.py ID=<run>  # same, registers the run and saves preds; compare: uv run python scripts/compare.py A B
make bench MODEL=model.py          # predict latency: mean, p50, p99 (perf_counter_ns, 20k calls)
make bench-suite                   # reference suite → experiments/latency_reference/local_<machine>.json; then scripts/colab_factor.py
make model-factor                  # local→Colab factor of THIS machine for model.py (idle machine; commit the JSON)
make harness MODEL=model.py SRC=data/val_shifted.npz BUDGET=10   # smoke with the official harness (+ checker)
make leaderboard                   # regenerates experiments/leaderboard.md and experiments/figs/leaderboard.png
make figures [IDS="a b"]           # redraws experiments/figs/<id>.png (one-page panel of each run) from the JSONs
make docs-figures                  # redraws docs/figures/ (README figures; run make eda first for the EDA ones)
make submit-check                  # simulates the submission from a clean clone
```

A full-budget harness run can take > 10 min of wall-clock time with fast models (IPC overhead dominates).
To iterate use `score_hat` + `make bench`; the full harness only to validate candidates.

## 5b. Environment and dependencies (uv)

- Manager: **uv**. Source of truth: `pyproject.toml` + `uv.lock` (both in git) + `.python-version` (3.13).
  Never `pip install` by hand, never edit `requirements.txt` by hand for the development environment.
- Create or recreate the environment: `uv sync --all-extras` (or `make setup`); the distillation also needs
  `--group distill` (PyTorch, training only). Add a dependency: `uv add <pkg>` (runtime) or
  `uv add --optional train <pkg>` / `uv add --optional dev <pkg>`; then commit `pyproject.toml` and `uv.lock`
  TOGETHER.
- numpy 2.4.x and numba 0.64.x are pinned with `constraint-dependencies` to match Colab's runtime (measured on
  5-Nov-2026 with `notebooks/colab_eval.ipynb`: Python 3.13.18, numpy 2.4.6, numba 0.64.0). Do not change them
  unless that notebook reports other versions in Colab.
- `requirements.txt` (what the judges install) holds ONLY `numpy>=2.1` and `numba>=0.61` (lower bounds). With
  exact pins, `pip` would replace Colab's preinstalled numpy/numba and could break the runtime. Any new inference
  dependency must be justified (§9) and checked not to pull anything heavy.
- CI: `uv sync --locked` (fails if `uv.lock` is stale) and a Python 3.12/3.13 matrix, plus a submission smoke with
  only `requirements.txt`.

## 6. Evaluation protocol (the ONLY valid way to claim "improvement")

Work cycle: train locally (or in Colab with a GPU only for large teacher models) → evaluate locally with
`score_hat` → register and review with `critic` → only delivery candidates are validated in Colab with the
official harness → deliver. Colab is also used to measure the local→Colab latency factor.
`score_hat` = prediction of the Score the harness would give in Colab, computed in seconds:
`√(60 / (8 · t̄_colab)) · Q`, with Q from the per-class hits/errors on `val_shifted` and
t̄_colab = latency measured locally × Colab factor. Contrasted with the real harness from time to time.

- Fixed splits (`scripts/make_splits.py`, seed 0): `train`, `val` (stratified) and `val_shifted`
  (val transformed with the shift model estimated in the EDA).
- `test_demo` is NOT used to train, tune or choose among many models (n = 400 → CI95 ≈ ±5 pp).
  It serves to estimate the kind of shift and as a final sanity check (veto).
- Primary metric: `score_hat` = expected Score with the per-class rates on `val_shifted` and the latency
  estimated in Colab (`src/tsclf/metrics/score.py`). Always report: per-class `a_k`, `min_k T_k`, mean/p99
  latency (local and estimated Colab) and the 95 % bootstrap CI.
- "Improvement" = Δ`score_hat` > 0 with a **paired** bootstrap CI that excludes 0. Otherwise it is noise and is
  reported as such. Compare only runs measured on the same machine: register the current model on yours first
  (`make eval MODEL=model.py ID=<date>-ref-<machine>`) and compare against that run.
- **Latency: Colab decides, not the local bench.** The harness overhead depends on how `predict` is written
  (exp. 20261110-latency-wrapper: the slowest path on the Mac was the fastest in Colab). Every change of the
  `predict` path (model.py, `inference/`, feature kernel) is validated with the A/B of
  `notebooks/colab_eval.ipynb`: same session, ≥ 3 rounds with rotated order, identical predictions or quality
  re-evaluated. The local estimate (bench × `factor_model` × harness ratio) is only for iterating and stops being
  valid when that path changes; after a new Colab measurement: `scripts/pull_colab_results.py` and
  `make model-factor` on each machine.
- Every experiment: `experiments/prereg/<id>.md` BEFORE running (hypothesis, success criterion, expected
  latency cost), `experiments/runs/<id>.json` AFTER (git sha, config, metrics) and one line in `EXPERIMENTS.md`.
  Negatives too.
- W&B is a mirror for dashboards and for bringing results from Colab; the source of truth is the repo's JSONs.

## 7. Code conventions

- Python 3.13 locally (Colab runtime measured: Python 3.13, numpy 2.4.x, numba 0.64.x). Code must also work on
  3.12 (CI matrix 3.12/3.13). ruff (format + lint), type hints, short numpy-style docstrings.
- Numba: `@njit(cache=False, nogil=True, fastmath={"contract", "arcp", "reassoc"})`.
  **`fastmath=True` is FORBIDDEN**: it includes `nnan`/`ninf` and silently breaks NaN handling.
- `Model.__init__` compiles and warms every kernel with synthetic samples (including one with NaN).
- `predict()` never raises: `try/except` → fallback class (the one with the largest `W_k`). Returns a native
  `int`. No prints, no logging, no avoidable allocations; buffers preallocated in `__init__`.
- The `predict` path (what weighs most in Colab's harness): no numpy on Python scalars and no parsing of `meta`
  that is not used; a single call to one kernel with few arguments (weights frozen by `make_predictor`); no input
  may compile a new numba signature after `__init__` (warm read-only and writable arrays; test
  `test_no_numba_compilation_after_setup`).
- Every inference feature or model has: a reference implementation (numpy/sklearn), a numerical parity test
  against the numba kernel and robustness tests (all-NaN, ±inf, constant, 1e6 values, unknown meta).
- Explicit seeds. Configs in YAML. No absolute paths.

## 8. How we work with Claude Code

- Non-trivial tasks: plan first (Plan mode) with hypothesis, success criterion and latency cost.
- Delegate verbose work to subagents and keep their summary:
  `sota-researcher` (literature and repos), `data-scientist` (EDA and shift), `eval-runner` (tests, harness,
  latency, registration), `latency-engineer` (profiling and numba), `critic` (adversarial review, no edits).
- Skills: `/experiment`, `/evaluate`, `/research`, `/submit-check`, `/handoff`, `/explain`; `scoring-theory`
  loads automatically when touching `decision/` or `metrics/`.
- Before opening a PR: `critic` must issue APPROVE, or the PR documents why its objection is ignored.
- Git (GitHub Flow): short branches `feat/…`, `exp/<id>-…`, `fix/…`; Conventional Commits; never push to `main`;
  every PR starts from an up-to-date `main` and targets `main` directly (no stacked PRs: they left commits out of
  `main` twice); PR with green CI and the teammate's approval. When closing an experiment PR, update
  `EXPERIMENTS.md`.
- Time-boxed research (≤ 45 min per question), always tied to a concrete project decision.
  On synthetic data, reverse-engineering the generator is usually worth more than generic SOTA from UCR/UEA.

## 8b. Explanations for the team

We are physicists / data scientists with a solid ML background, but not specialists in everything. When you
introduce a concept beyond basic ML (calibration, test-time adaptation, distillation, paired bootstrap, logit
adjustment, a new technique from a paper…):
- Add 2–4 lines in plain language: what it is, the intuition (with a numerical example or an analogy) and why it
  matters IN THIS project. Then the technical detail.
- Formulas in LaTeX (`$...$` inline, `$$...$$` block), defining every symbol the first time.
- To go deeper: `/explain <concept>`.
- Do not simplify to the point of being wrong: if an intuition has limits, say so.

## 9. Never

- Edit `contest/` or `data/`; copy or modify `harness.py` / `competition_api.py`.
- Use `test_demo` to train, tune or select among many variants.
- Claim an improvement without the protocol of §6, or a latency improvement without `make bench` (and the Colab
  A/B for any change of the `predict` path).
- Add heavy dependencies to `requirements.txt` or use GPU, multithreading or network at inference.
- Rely on behaviours that depend on quirks of the train file (order, indices, duplicates).
