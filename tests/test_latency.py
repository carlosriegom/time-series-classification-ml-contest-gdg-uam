import numpy as np
import pytest

from tsclf.inference.runtime import nan_safe_mean, synthetic_samples
from tsclf.metrics.latency import _make_trees, _trees_predict, reference_suite, summarize_ns

pytestmark = pytest.mark.fast


def trees_reference(x, feature, threshold, leaf):
    n_trees, n_inner = feature.shape
    acc = np.zeros(leaf.shape[2], dtype=np.float32)
    for t in range(n_trees):
        i = 0
        while i < n_inner:
            i = 2 * i + 1 if x[feature[t, i]] <= threshold[t, i] else 2 * i + 2
        acc += leaf[t, i - n_inner]
    return int(np.argmax(acc))


def test_trees_kernel_parity():
    feature, threshold, leaf = _make_trees()
    rng = np.random.default_rng(1)
    for _ in range(50):
        x = rng.normal(size=64).astype(np.float32)
        assert _trees_predict(x, feature, threshold, leaf) == trees_reference(
            x, feature, threshold, leaf
        )


@pytest.mark.robustness
def test_nan_safe_mean_parity_and_robustness():
    for x in synthetic_samples():
        finite = x[np.isfinite(x)]
        ref = float(finite.astype(np.float64).mean()) if finite.size else 0.0
        assert np.isclose(nan_safe_mean(x), ref, rtol=1e-6, atol=1e-9)
    assert nan_safe_mean(np.full((4, 256), np.inf, dtype=np.float32)) == 0.0
    assert nan_safe_mean(np.full((4, 256), 1e6, dtype=np.float32)) == pytest.approx(1e6)


def test_summary_and_suite_shape():
    s = summarize_ns(np.array([1000, 2000, 3000]))
    assert s["mean_us"] == 2.0 and s["p50_us"] == 2.0 and s["max_us"] == 3.0
    suite = reference_suite(n_calls=200, repeats=1, warmup=10)
    assert set(suite) == {
        "empty_python_call",
        "numpy_mean_4x256",
        "numba_nan_mean_4x256",
        "numba_100_trees_depth6",
    }
    assert all(v["mean_us"] > 0 for v in suite.values())


def test_model_factor_entry_keeps_the_suite_fields():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "model_factor.py"
    spec = importlib.util.spec_from_file_location("model_factor", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    entry = mod.factor_entry({"factor": 1.94, "log_sd": 0.3}, 12.0, [6.0, 6.2, 5.8], "x.json")
    assert entry["factor"] == 1.94 and entry["factor_model"] == 2.0
    assert (
        entry["factor_model_log_sd"] == mod.DEFAULT_LOG_SD
        and "x.json" in entry["factor_model_source"]
    )
    assert mod.factor_entry({}, 12.0, [4.0], "x.json")["factor_model"] == 3.0
