import json

import numpy as np
import pytest

from tsclf import registry
from tsclf.evaluation import FAILED, dataset_metrics

pytestmark = pytest.mark.fast


def test_register_and_leaderboard(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(registry, "PREREG", tmp_path / "prereg")
    monkeypatch.setattr(registry, "LEADERBOARD", tmp_path / "leaderboard.md")
    monkeypatch.setattr(
        registry, "git_state", lambda: {"git_sha": "abc", "git_dirty": False, "branch": "x"}
    )
    registry.register_run("b", {"score_hat": 10.0, "score_hat_ci": [9.0, 11.0]}, decision="adopt")
    registry.register_run("a", {"score_hat": 20.0, "latency_colab_us": 5.0})
    registry.register_run("m", {"summary": "speed of light"}, kind="measurement")
    with pytest.raises(FileExistsError):
        registry.register_run("a", {})
    rec = json.loads((tmp_path / "runs" / "a.json").read_text(encoding="utf-8"))
    assert {"id", "git_sha", "git_dirty", "branch", "metrics", "decision"} <= set(rec)
    text = (tmp_path / "leaderboard.md").read_text(encoding="utf-8")
    assert text.index("| a |") < text.index("| b |")
    assert "speed of light" in text


def test_dataset_metrics_counts_failures_as_wrong():
    y = np.repeat(np.arange(8), 10)
    pred = y.copy()
    pred[:5] = FAILED
    m = dataset_metrics(y, pred, 1e-4, n_boot=50, nmax=1e7)
    assert m["n_failed"] == 5
    assert m["a_k"][0] == 0.5 and m["e_k"][0] == 0.5
    assert m["score_hat_ci"][0] <= m["score_hat"] <= m["score_hat_ci"][1]


def test_register_refuses_dirty_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(registry, "LEADERBOARD", tmp_path / "leaderboard.md")
    monkeypatch.setattr(
        registry, "git_state", lambda: {"git_sha": "abc", "git_dirty": True, "branch": "x"}
    )
    with pytest.raises(RuntimeError):
        registry.register_run("d", {"score_hat": 1.0})
    registry.register_run("d", {"score_hat": 1.0}, allow_dirty=True)
    assert "abc+dirty" in (tmp_path / "leaderboard.md").read_text(encoding="utf-8")


def _preds_file(path, versions, y, pred, bench_us):
    np.savez_compressed(
        path,
        bench_mean_us=np.float64(bench_us),
        bench_repeat_means_us=np.full(5, bench_us) * np.linspace(0.98, 1.02, 5),
        data_versions=np.array(json.dumps(versions)),
        y_pred__val_shifted=pred.astype(np.int8),
        y_true__val_shifted=y.astype(np.int8),
    )


def test_compare_runs_refuses_different_data_and_detects_speedup(tmp_path, monkeypatch):
    from tsclf import evaluation
    from tsclf.evaluation import IncomparableRuns, compare_runs

    # hermetic: no calibration files (ratio 1.0, f_Colab 1.0, default N_max)
    monkeypatch.setattr(evaluation, "EXPERIMENTS", tmp_path)
    monkeypatch.setattr(evaluation.warnings, "warn", lambda *a, **k: None)

    rng = np.random.default_rng(0)
    y = rng.integers(0, 8, 4000)
    pred = np.where(rng.random(4000) < 0.8, y, rng.integers(0, 8, 4000))
    v1 = {"val_shifted.npz": "aaa", "splits.npz": "s"}
    _preds_file(tmp_path / "a.npz", v1, y, pred, 20.0)
    _preds_file(tmp_path / "b.npz", v1, y, pred, 5.0)
    _preds_file(tmp_path / "c.npz", {**v1, "val_shifted.npz": "bbb"}, y, pred, 5.0)
    _preds_file(tmp_path / "m.npz", {"val_shifted.npz": "missing", "splits.npz": "s"}, y, pred, 5.0)
    with pytest.raises(IncomparableRuns):
        compare_runs(tmp_path / "a.npz", tmp_path / "c.npz", n_boot=100)
    with pytest.raises(IncomparableRuns):
        compare_runs(tmp_path / "m.npz", tmp_path / "m.npz", n_boot=100)
    r = compare_runs(tmp_path / "a.npz", tmp_path / "b.npz", n_boot=300)
    assert r["verdict"] in ("IMPROVEMENT", "FRAGILE")
    assert all(s["delta"] > 0 for s in r["scenarios"].values())
    same = compare_runs(tmp_path / "a.npz", tmp_path / "a.npz", n_boot=300)
    assert same["verdict"] == "NOISE"


def test_npz_content_hash_ignores_zip_timestamps(tmp_path, monkeypatch):
    import io
    import zipfile

    from tsclf.evaluation import npz_content_sha256

    def write_npz(path, arrays, date_time):
        with zipfile.ZipFile(path, "w") as z:
            for name, arr in arrays.items():
                buf = io.BytesIO()
                np.save(buf, arr)
                z.writestr(zipfile.ZipInfo(f"{name}.npy", date_time=date_time), buf.getvalue())

    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    write_npz(tmp_path / "a.npz", {"series": x, "labels": np.arange(3)}, (2020, 1, 1, 0, 0, 0))
    write_npz(tmp_path / "b.npz", {"labels": np.arange(3), "series": x}, (2026, 11, 9, 1, 2, 4))
    assert (tmp_path / "a.npz").read_bytes() != (tmp_path / "b.npz").read_bytes()
    assert npz_content_sha256(tmp_path / "a.npz") == npz_content_sha256(tmp_path / "b.npz")
    np.savez(tmp_path / "c.npz", series=x + 1, labels=np.arange(3))
    assert npz_content_sha256(tmp_path / "c.npz") != npz_content_sha256(tmp_path / "a.npz")
    assert npz_content_sha256(tmp_path / "missing.npz") is None


def test_colab_latency_uses_this_machines_factor_and_colab_harness_ratio(tmp_path, monkeypatch):
    from tsclf import evaluation
    from tsclf.metrics import latency

    monkeypatch.setattr(evaluation, "EXPERIMENTS", tmp_path)
    monkeypatch.setattr(evaluation.warnings, "warn", lambda *a, **k: None)
    monkeypatch.setattr(latency, "environment_info", lambda: {"platform": "macOS-x", "cpu": "M9"})
    factors = {"machines": {"macos-m9": {"factor": 4.0}, "windows-other": {"factor": 2.0}}}
    (tmp_path / "colab_latency_factor.json").write_text(json.dumps(factors), encoding="utf-8")
    local = {"bench_us": [1.0, 100.0], "ratio": [1.2, 1.2], "valid_bench_range_us": [1.0, 100.0]}
    (tmp_path / "harness_latency_factor.json").write_text(json.dumps(local), encoding="utf-8")

    lat = evaluation.colab_latency(10.0, [10.0])  # no Colab ratio yet -> local ratio
    assert lat["colab_factor"] == 4.0 and lat["harness_ratio_source"] == "local"
    assert np.isclose(lat["t_point_s"], 10.0 * 4.0 * 1.2 / 1e6)

    colab = {"bench_us": [30.0], "ratio": [1.6], "valid_bench_range_us": [30.0, 30.0]}
    (tmp_path / "harness_latency_factor_colab.json").write_text(json.dumps(colab), encoding="utf-8")
    lat = evaluation.colab_latency(10.0, [10.0])
    assert lat["harness_ratio_source"] == "colab" and lat["harness_extrapolated"]  # 40 != 30
    assert np.isclose(lat["t_point_s"], 10.0 * 4.0 * 1.6 / 1e6)  # looked up at 40 us Colab bench

    assert evaluation.colab_latency(10.0, [10.0], "windows-other")["colab_factor"] == 2.0
    unknown = evaluation.colab_latency(10.0, [10.0], "linux-unknown")
    assert unknown["colab_factor"] == 1.0 and not unknown["colab_calibrated"]


def test_compare_runs_refuses_different_machines(tmp_path, monkeypatch):
    from tsclf import evaluation
    from tsclf.evaluation import IncomparableRuns, compare_runs

    monkeypatch.setattr(evaluation, "EXPERIMENTS", tmp_path)
    monkeypatch.setattr(evaluation.warnings, "warn", lambda *a, **k: None)
    y = np.arange(800) % 8
    v = {"val_shifted.npz": "aaa", "splits.npz": "s"}
    for name, machine in (("a", "macos-m3"), ("b", "windows-x")):
        _preds_file(tmp_path / f"{name}.npz", v, y, y, 10.0)
        with np.load(tmp_path / f"{name}.npz") as z:
            data = dict(z)
        np.savez_compressed(tmp_path / f"{name}.npz", machine=np.array(machine), **data)
    with pytest.raises(IncomparableRuns, match="different machines"):
        compare_runs(tmp_path / "a.npz", tmp_path / "b.npz", n_boot=50)


def test_colab_latency_additive_reading(tmp_path, monkeypatch):
    from tsclf import evaluation

    monkeypatch.setattr(evaluation, "EXPERIMENTS", tmp_path)
    monkeypatch.setattr(evaluation.warnings, "warn", lambda *a, **k: None)
    factors = {"machines": {"m": {"factor": 2.0}}}
    (tmp_path / "colab_latency_factor.json").write_text(json.dumps(factors), encoding="utf-8")
    colab = {"bench_us": [30.0], "ratio": [1.5], "valid_bench_range_us": [30.0, 30.0]}
    (tmp_path / "harness_latency_factor_colab.json").write_text(json.dumps(colab), encoding="utf-8")
    lat = evaluation.colab_latency(5.0, [5.0], "m")  # Colab bench 10 us
    assert np.isclose(lat["t_point_s"], 15e-6)  # ratio reading: 10 * 1.5
    assert np.isclose(lat["t_point_additive_s"], 25e-6)  # additive: 10 + (45 - 30)
