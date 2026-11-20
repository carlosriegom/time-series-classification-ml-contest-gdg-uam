"""Where the evaluation figures live and how they are (re)generated from the run registry.

- ``experiments/figs/<id>.png``: one-page summary of each registered run (committed).
- ``experiments/figs/leaderboard.png``: overview of all scored runs (committed).
- ``results/eval/<name>.png``, ``results/compare/<a>__vs__<b>.png``, ``results/train/*.png``:
  figures of unregistered evaluations, comparisons and training runs (gitignored).

Like ``scripts/compare.py``, the figures re-derive every run's Colab latency from its raw bench
numbers with the CURRENT calibrations (machine factor, harness ratio, N_max), so runs measured
before and after a recalibration are drawn on the same footing. Importing this module does not
touch the matplotlib backend; scripts call ``use_agg()`` first.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from tsclf.paths import EXPERIMENTS, RESULTS
from tsclf.registry import load_runs

FIGS = EXPERIMENTS / "figs"


def use_agg() -> None:
    """Headless backend for scripts (call before any figure is created)."""
    import matplotlib

    matplotlib.use("Agg")


def _val_shifted_hash(record: dict) -> str | None:
    return ((record.get("metrics") or {}).get("data_versions") or {}).get("val_shifted.npz")


def current_estimate(record: dict) -> dict:
    """Copy of ``record`` whose latency-dependent numbers use the current calibrations.

    Re-derived together, so a figure stays coherent: Colab latency, score_hat and its CI, the
    class terms T_k of every dataset (the T_k panel) and the additive latency reading. Needs the
    raw bench (``latency_local_us``), the machine and the val_shifted rates; a run missing any
    of them is returned unchanged. The CI is rescaled by the same factor as the point estimate
    (exact when the N_max cap does not bind, which holds for every run so far).

    A run with ``latency_colab_us_measured`` (harness latency of that very model measured in
    Colab) or ``latency_colab_us_scaled`` (a measured reference latency times a same-session A/B
    ratio; weaker: it assumes the ratio holds across Colab sessions) uses it instead of the
    calibration chain. Measured:
    Colab) uses it instead of the calibration chain: the harness overhead depends on how
    ``predict`` is written, so a measured value beats any factor.
    """
    from tsclf.evaluation import colab_latency, n_max
    from tsclf.metrics.score import class_terms, score_hat

    r = copy.deepcopy(record)
    m = r.get("metrics") or {}
    lat = m.get("latency_local_us") or {}
    d = (m.get("datasets") or {}).get("val_shifted")
    if not (lat.get("mean_us") and m.get("machine") and d and m.get("score_hat")):
        return r
    est = colab_latency(
        lat["mean_us"], lat.get("repeat_means_us") or [lat["mean_us"]], m["machine"]
    )
    # measured for this model, else scaled from a same-session A/B ratio (see registry legend)
    measured = m.get("latency_colab_us_measured") or m.get("latency_colab_us_scaled")
    if measured:
        est = {**est, "t_point_s": float(measured) * 1e-6, "t_point_additive_s": None}
        for stale in ("latency_colab_us_additive", "score_hat_harness_additive"):
            m.pop(stale, None)
    nmax = n_max()
    s = score_hat(np.asarray(d["a_k"]), np.asarray(d["e_k"]), est["t_point_s"], nmax)
    ratio = s / m["score_hat"]
    prev = m.get("latency_colab_us")
    if prev is None or abs(ratio - 1) > 0.01 or abs(est["t_point_s"] * 1e6 / prev - 1) > 0.01:
        m["recalibrated"] = True
        m["registered_latency_colab_us"] = prev
    m.update(
        latency_colab_us=est["t_point_s"] * 1e6,
        score_hat=s,
        score_hat_ci=[c * ratio for c in (m.get("score_hat_ci") or [m["score_hat"]] * 2)],
        colab_factor=est["colab_factor"],
        colab_factor_calibrated=est["colab_calibrated"],
        harness_ratio=est["harness_ratio"],
        n_max=nmax,
    )
    for ds in m["datasets"].values():
        if ds.get("a_k") is not None and ds.get("e_k") is not None:
            ds["T_k"] = class_terms(
                np.asarray(ds["a_k"]), np.asarray(ds["e_k"]), est["t_point_s"], nmax
            ).tolist()
    t_add = est.get("t_point_additive_s")
    if t_add is not None:
        m["latency_colab_us_additive"] = t_add * 1e6
        m["score_hat_harness_additive"] = score_hat(
            np.asarray(d["a_k"]), np.asarray(d["e_k"]), t_add, nmax
        )
    return r


def comparable_runs(record: dict, runs: list[dict] | None = None) -> list[dict]:
    """Other scored runs on the same val_shifted (content hash) AND machine as ``record``."""
    runs = load_runs() if runs is None else runs
    ref = _val_shifted_hash(record)
    machine = (record.get("metrics") or {}).get("machine")
    return [
        current_estimate(r)
        for r in runs
        if r.get("id") != record.get("id")
        and (r.get("metrics") or {}).get("score_hat") is not None
        and _val_shifted_hash(r) == ref
        and (r.get("metrics") or {}).get("machine") == machine
    ]


def run_figure_path(run_id: str) -> Path:
    return FIGS / f"{run_id}.png"


def write_run_figure(record: dict, path: Path | None = None) -> Path:
    """Summary figure of one run (registered: ``experiments/figs/<id>.png`` by default)."""
    from tsclf.report import figures

    fig = figures.run_summary(current_estimate(record), comparable_runs(record))
    return figures.save(fig, path or run_figure_path(record["id"]))


def write_leaderboard_figure(runs: list[dict] | None = None) -> Path:
    from tsclf.report import figures

    runs = load_runs() if runs is None else runs
    return figures.save(
        figures.leaderboard([current_estimate(r) for r in runs]), FIGS / "leaderboard.png"
    )


def eval_figure_path(name: str) -> Path:
    return RESULTS / "eval" / f"{name}.png"


def compare_figure_path(run_a: str, run_b: str) -> Path:
    return RESULTS / "compare" / f"{run_a}__vs__{run_b}.png"


def train_figure_path(name: str) -> Path:
    return RESULTS / "train" / f"{name}.png"
