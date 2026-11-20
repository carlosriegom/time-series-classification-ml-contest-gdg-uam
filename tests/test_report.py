"""Figures of runs, leaderboard and comparisons (synthetic records: no data files needed)."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from tsclf.metrics.score import class_rates, class_terms, confusion_from_predictions
from tsclf.report import figures

pytestmark = pytest.mark.fast


def _dataset(rng, n=800, acc=0.8):
    y = np.arange(n) % 8
    pred = np.where(rng.random(n) < acc, y, rng.integers(0, 8, n))
    cm = confusion_from_predictions(y, pred)
    a, e = class_rates(cm)
    T = class_terms(a, e, 20e-6, 1e7)
    return {
        "n": n,
        "accuracy": float(np.mean(pred == y)),
        "a_k": a.tolist(),
        "e_k": e.tolist(),
        "T_k": T.tolist(),
        "confusion": cm.tolist(),
    }


def _record(run_id="r1", vs_hash="h1", with_hist=True, with_test=True, seed=0):
    rng = np.random.default_rng(seed)
    ds = {"val": _dataset(rng, acc=0.85), "val_shifted": _dataset(rng, acc=0.7)}
    if with_test:
        ds["test_demo"] = _dataset(rng, n=400, acc=0.6)
    lat = {"mean_us": 7.0, "p50_us": 6.9, "p99_us": 9.5, "repeat_means_us": [7.0] * 5}
    if with_hist:
        lat.update(hist_edges_us=np.geomspace(5, 12, 41).tolist(), hist_counts=[100] * 40)
    T = np.asarray(ds["val_shifted"]["T_k"])
    score = float(np.exp(np.log(T).mean()))
    metrics = {
        "score_hat": score,
        "score_hat_ci": [score * 0.8, score * 1.2],
        "min_class_acc": min(ds["val_shifted"]["a_k"]),
        "a_k": ds["val_shifted"]["a_k"],
        "latency_local_us": lat,
        "latency_colab_us": 20.0,
        "latency_colab_us_additive": 24.0,
        "score_hat_harness_additive": score * 0.9,
        "colab_factor": 2.0,
        "colab_factor_calibrated": True,
        "harness_ratio": 1.4,
        "n_max": 4e6,
        "machine": "test-cpu",
        "setup_s": 0.5,
        "datasets": ds,
        "data_versions": {"val_shifted.npz": vs_hash},
    }
    return {
        "id": run_id,
        "date": f"2026-11-0{seed + 1}T00:00:00",
        "git_sha": "abc1234",
        "git_dirty": False,
        "decision": "pending",
        "metrics": metrics,
    }


def test_wilson_bounds():
    lo, hi = figures.wilson([0, 10, 5], [10, 10, 10])
    assert lo[0] == 0 and 0 < hi[0] < 0.4
    assert hi[1] == pytest.approx(1.0) and lo[1] > 0.6
    assert lo[2] < 0.5 < hi[2]


@pytest.mark.parametrize("with_hist,with_test", [(True, True), (False, False)])
def test_run_summary_writes_png(tmp_path, with_hist, with_test):
    rec = _record(with_hist=with_hist, with_test=with_test)
    fig = figures.run_summary(rec, [_record("r0", seed=1)])
    assert len(fig.axes) >= 6
    out = figures.save(fig, tmp_path / "run.png")
    assert out.exists() and out.stat().st_size > 10_000


def test_leaderboard_marks_runs_on_another_val_shifted(tmp_path):
    runs = [_record("new", "h1", seed=2), _record("old", "h0", seed=0)]
    fig = figures.leaderboard(runs)
    labels = [t.get_text() for t in fig.axes[1].get_yticklabels()]
    assert "old *" in labels and "new" in labels
    assert figures.save(fig, tmp_path / "lb.png").exists()
    assert figures.save(figures.leaderboard([]), tmp_path / "empty.png").exists()


def test_per_class_delta_detects_the_fixed_class(tmp_path):
    y = np.arange(1600) % 8
    pred_a = y.copy()
    pred_a[(y == 3) & (np.arange(1600) % 3 == 0)] = 0  # A misses a third of class 3
    pred_b = y.copy()
    d = figures.per_class_delta(y, pred_a, pred_b, n_boot=300)
    assert d[3, 0] > 0.3 and d[3, 1] > 0  # CI excludes 0
    assert np.allclose(d[np.arange(8) != 3, 0], 0)
    fig = figures.comparison("A", "B", y, pred_a, pred_b, None)
    assert figures.save(fig, tmp_path / "cmp.png").exists()


def test_training_figure(tmp_path):
    fig = figures.training([1.0, 0.7, 0.5], [0.6, 0.7, 0.72], np.full(8, 0.5), np.full(8, 0.6))
    assert figures.save(fig, tmp_path / "train.png").exists()


def _perfect_and_zero_record():
    """val_shifted with class sizes of the real split and a_k in {0, 1} (rounding edge case)."""
    rec = _record()
    sizes = [3198, 2807, 2789, 2383, 2398, 2433, 2024, 1974]
    cm = np.zeros((8, 10), int)
    for k, n in enumerate(sizes):
        if k == 5:
            cm[k, 4] = n  # recall 0
        else:
            cm[k, k] = n  # recall 1
    a, e = class_rates(cm)
    ds = rec["metrics"]["datasets"]["val_shifted"]
    ds.update(
        confusion=cm.tolist(),
        a_k=a.tolist(),
        e_k=e.tolist(),
        T_k=class_terms(a, e, 20e-6, 1e7).tolist(),
    )
    return rec


def test_figures_survive_recall_0_and_1_and_point_outside_ci(tmp_path):
    lo, hi = figures.wilson([2789, 0], [2789, 2433])
    assert hi[0] == 1.0 and lo[1] == 0.0
    rec = _perfect_and_zero_record()
    rec["metrics"]["score_hat_ci"] = [rec["metrics"]["score_hat"] * 1.1] * 2  # point below its CI
    assert figures.save(figures.run_summary(rec, []), tmp_path / "edge.png").exists()
    assert figures.save(figures.leaderboard([rec]), tmp_path / "edge_lb.png").exists()
    v, lo, hi = np.array([0.5]), np.array([0.6]), np.array([0.4])
    assert all((x >= 0).all() for x in figures._err(v, lo, hi))


def test_leaderboard_marks_other_machine():
    a, b = _record("new", seed=2), _record("old", seed=0)
    b["metrics"]["machine"] = "windows-cpu"
    labels = [t.get_text() for t in figures.leaderboard([a, b]).axes[1].get_yticklabels()]
    assert "old *" in labels and "new" in labels


def test_log_histogram_handles_zero_timings():
    from tsclf.metrics.latency import log_histogram_us

    ns = np.r_[np.zeros(150), np.full(850, 120)]  # 15 % of calls read 0 ns
    h = log_histogram_us(ns)
    assert sum(h["hist_counts"]) == 1000 and h["hist_edges_us"][0] > 0
    assert log_histogram_us(np.zeros(10)) == {"hist_edges_us": [], "hist_counts": []}


def test_system_load_is_optional(monkeypatch):
    from tsclf.metrics import latency

    monkeypatch.delattr(latency.os, "getloadavg", raising=False)  # Windows has no getloadavg
    assert latency.system_load() is None
    assert latency.load_warning(None) is None
    assert latency.load_warning(8.7, n_cpus=8) is True
    assert latency.load_warning(1.0, n_cpus=8) is False


def test_current_estimate_rescales_with_current_calibration(monkeypatch):
    from tsclf import evaluation
    from tsclf.report import runs

    rec = _record()
    old = rec["metrics"]["score_hat"]
    monkeypatch.setattr(evaluation, "n_max", lambda: 4e6)
    monkeypatch.setattr(
        evaluation,
        "colab_latency",
        lambda mean, reps, machine: {
            "t_point_s": 80e-6,
            "colab_factor": 4.0,
            "colab_calibrated": True,
            "harness_ratio": 1.4,
            "t_point_additive_s": 90e-6,
        },
    )
    new = runs.current_estimate(rec)["metrics"]
    assert new["recalibrated"] and new["latency_colab_us"] == pytest.approx(80.0)
    assert new["score_hat"] < old  # 4x slower than registered (20 us)
    assert new["score_hat_ci"][0] < new["score_hat"] < new["score_hat_ci"][1]
    # everything the figure draws moves together: T_k bars, additive reading
    T = np.asarray(new["datasets"]["val_shifted"]["T_k"])
    assert np.exp(np.log(T).mean()) == pytest.approx(new["score_hat"])
    assert new["latency_colab_us_additive"] == pytest.approx(90.0)
    assert new["score_hat_harness_additive"] < new["score_hat"]
    # a harness latency measured in Colab for that very model overrides the calibration chain
    rec["metrics"]["latency_colab_us_measured"] = 40.0
    meas = runs.current_estimate(rec)["metrics"]
    assert meas["latency_colab_us"] == pytest.approx(40.0)
    assert meas["score_hat"] == pytest.approx(new["score_hat"] * 2**0.5)
    assert "latency_colab_us_additive" not in meas
    del rec["metrics"]["latency_colab_us_measured"]
    del rec["metrics"]["machine"]  # unknown machine: left untouched
    assert runs.current_estimate(rec)["metrics"]["score_hat"] == old


def test_figure_link_in_leaderboard(tmp_path, monkeypatch):
    from tsclf import registry

    monkeypatch.setattr(registry, "EXPERIMENTS", tmp_path)
    assert registry._figure_link("r1") == "—"
    (tmp_path / "figs").mkdir()
    (tmp_path / "figs" / "r1.png").write_bytes(b"png")
    assert registry._figure_link("r1") == "[png](figs/r1.png)"
