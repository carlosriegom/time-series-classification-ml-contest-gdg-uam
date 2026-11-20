# ADR 0002 — Score-driven design and evaluation protocol

- Status: accepted (2026-11-01)

## Context
$\text{Score}\approx\sqrt{60/(8\bar t)}\;Q$ with $Q=\big(\prod_k (a_k-\lambda e_k)a_k^2\big)^{1/8}$. Latency
and per-class recall trade off at a known exchange rate
($d\ln\text{Score}=-\tfrac12 d\ln\bar t+\tfrac18\sum_k W_k\,da_k$). A single class below ≈ 25 % recall hits the
floor and multiplies the score by ≈ 0.3. A full harness run with a fast model takes minutes of wall time, and
`test_demo` has only 400 samples (±5 pp).

## Decision
- **Primary metric `score_hat`** (`src/tsclf/metrics/score.py`): the analytic expected score from per-class
  rates on `val_shifted` and the latency measured locally × the Colab factor, with a uniform test prior.
  `official_score` is verified to 1e-12 against `harness.class_geomean_score`, and `score_hat` reproduces the
  slide examples.
- **"Improvement"** = Δscore_hat whose **paired, class-stratified bootstrap** CI95 excludes 0. Anything else is
  reported as noise.
- **Pre-registration** of each experiment (`experiments/prereg/<id>.md`) before running it, plus a run record
  afterwards, including negative results.
- **Decision layer** (`src/tsclf/decision/policy.py`): per-class biases on uniform-prior log-posteriors, fitted
  by coordinate ascent (or a damped fixed-point iteration) on held-out predictions, plus an optional abstention
  margin. In simulation: +35–37 % over argmax under heterogeneous class difficulty, and ±0.1 % when difficulty
  is homogeneous.
- **Latency calibration:** a reference micro-benchmark suite runs locally and in Colab, and the factor is the
  median of the per-test ratios. The harness's own overhead per sample is measured once ("speed of light") to
  bound the reachable $N$.
- `test_demo` is used only to estimate the shift and as a final sanity check, never for selection.

## Alternatives rejected
- Selecting by accuracy or macro-F1: they ignore latency and the per-class geometric mean.
- Selecting by full harness runs: too slow to iterate, and noisy on small files.
- An unpaired bootstrap: wider CIs, which hide real small gains.

## Consequences
Every candidate needs per-class rates on `val_shifted` plus a latency benchmark, and `score_hat` is only as
good as the shift model behind `val_shifted` and the Colab factor. Both get revalidated against the real
harness in Colab before submitting.
