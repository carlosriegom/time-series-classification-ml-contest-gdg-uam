import numpy as np
import pytest
from competition_api import load_dataset

from tsclf.data.splits import save_harness_npz, strata_keys, stratified_split

pytestmark = pytest.mark.fast


def synthetic(n: int = 4000, seed: int = 0):
    rng = np.random.default_rng(seed)
    labels = rng.choice(8, size=n, p=np.linspace(2, 1, 8) / np.linspace(2, 1, 8).sum())
    meta = {
        "sample_rate": rng.choice([1.0, 2.0], size=n),
        "group": rng.choice(np.array(["A", "B", "C"]), size=n),
        "level": rng.uniform(-4, 4, size=n),
    }
    return labels, meta


def test_split_is_deterministic_disjoint_and_complete():
    labels, meta = synthetic()
    keys = strata_keys(labels, meta)
    tr1, va1 = stratified_split(keys, 0.2, seed=0)
    tr2, va2 = stratified_split(keys, 0.2, seed=0)
    np.testing.assert_array_equal(tr1, tr2)
    np.testing.assert_array_equal(va1, va2)
    assert np.intersect1d(tr1, va1).size == 0
    assert len(tr1) + len(va1) == len(labels)
    _, va3 = stratified_split(keys, 0.2, seed=1)
    assert not np.array_equal(va1, va3)


def test_split_is_stratified_by_class_and_meta():
    labels, meta = synthetic()
    keys = strata_keys(labels, meta)
    _, va = stratified_split(keys, 0.2, seed=0)
    frac_class = np.bincount(labels[va], minlength=8) / np.bincount(labels, minlength=8)
    assert np.all(np.abs(frac_class - 0.2) < 0.02)
    for g in "ABC":
        m = meta["group"] == g
        assert abs(np.isin(np.flatnonzero(m), va).mean() - 0.2) < 0.02


def test_strata_keys_without_meta():
    labels = np.array([0, 1, 1, 2])
    np.testing.assert_array_equal(strata_keys(labels, {}), labels)


def test_harness_npz_roundtrip(tmp_path):
    labels, meta = synthetic(50)
    series = np.random.default_rng(1).normal(size=(50, 4, 256)).astype(np.float32)
    series[0, 1, :10] = np.nan
    path = tmp_path / "val.npz"
    save_harness_npz(path, series, labels, meta, np.arange(100, 150))
    ds = load_dataset(path)
    np.testing.assert_array_equal(ds.series, series)
    np.testing.assert_array_equal(ds.labels, labels)
    np.testing.assert_array_equal(ds.sample_index, np.arange(100, 150))
    assert set(ds.meta) == {"sample_rate", "group", "level"}
    s = ds[3]
    assert s.meta["group"] == meta["group"][3]
    assert isinstance(s.meta["level"], float)
