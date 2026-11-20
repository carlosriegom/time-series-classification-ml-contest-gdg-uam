"""Unit tests of the EDA helpers (synthetic data only: no data files needed)."""

import numpy as np
import pytest

from tsclf.eda import clean, compare, stats
from tsclf.eda.data import Split

pytestmark = pytest.mark.fast


def _split(series, labels=None, level=None):
    n = len(series)
    meta = {
        "sample_rate": np.ones(n),
        "group": np.array(["B"] * n),
        "level": np.zeros(n) if level is None else np.asarray(level, float),
    }
    labels = np.zeros(n, dtype=np.int64) if labels is None else np.asarray(labels)
    return Split("synthetic", np.asarray(series, np.float32), labels, meta, np.arange(n))


def test_interpolate_nan_interior_edges_and_all_nan():
    x = np.array([[np.nan, 1.0, np.nan, 3.0, np.nan], [np.nan] * 5])
    out = clean.interpolate_nan(x)
    np.testing.assert_allclose(out[0], [1.0, 1.0, 2.0, 3.0, 3.0])
    np.testing.assert_allclose(out[1], 0.0)
    assert np.isnan(x).sum() == 8  # input untouched


def test_despike_flags_only_the_injected_spike():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 4, 256))
    x[3, 2, 100] += 60.0
    cleaned, mask = clean.despike(x)
    assert mask.sum() == 1 and mask[3, 2, 100]
    assert abs(cleaned[3, 2, 100] - (x[3, 2, 99] + x[3, 2, 101]) / 2) < 1e-9


def test_prepare_removes_level_and_keeps_masks():
    rng = np.random.default_rng(1)
    s = rng.normal(size=(6, 4, 256))
    s[0, 1, 10:13] = np.nan
    p = clean.prepare(_split(s + 2.5, level=np.full(6, 2.5)))
    assert p.nan_mask.sum() == 3 and p.nan_mask[0, 1, 11]
    np.testing.assert_allclose(
        np.median(p.x, -1), np.median(clean.interpolate_nan(s), -1), atol=1e-5
    )


def test_run_lengths_and_gap_table():
    np.testing.assert_array_equal(stats.run_lengths(np.array([0, 1, 1, 0, 1], bool)), [2, 1])
    m = np.zeros((2, 4, 20), bool)
    m[1, 3, 5:9] = True
    g = stats.gap_table(m)
    assert g.to_dict("records") == [{"sample": 1, "channel": 3, "start": 5, "length": 4}]


def test_time_asymmetry_sign_and_reversal():
    t = np.arange(256)
    saw = (t % 32) / 32.0  # slow rise, sudden fall
    x = np.stack([saw, saw[::-1]])[:, None, :]
    dskew = stats.moment(np.diff(x[:, 0], axis=-1), 3)
    assert dskew[0] < -1 and dskew[1] > 1
    trev = stats.time_reversal(x[:, 0], 1)
    assert trev[0] < 0 < trev[1]


def test_xcorr_finds_a_delay():
    rng = np.random.default_rng(2)
    src = rng.normal(size=(20, 300))
    x = np.stack([src[:, 10:266], src[:, 5:261]], axis=1)  # ch1(t + 5) = ch0(t)
    lags = np.arange(-8, 9)
    r = stats.xcorr(x, 0, 1, lags).mean(0)
    assert lags[np.argmax(r)] == 5 and r.max() > 0.95


def test_lagged_regression_recovers_a_leaky_integrator():
    rng = np.random.default_rng(3)
    u = rng.normal(size=(40, 256))
    y = np.zeros_like(u)
    for k in range(1, 256):
        y[:, k] = 0.85 * y[:, k - 1] + 0.1 * u[:, k]
    out = stats.lagged_regression(np.stack([u, y], 1), target=1, source=0, lags=[0], ar=True)
    assert out["r2"] > 0.999 and abs(out["a_ar1"] - 0.85) < 0.01 and abs(out["b_lag0"] - 0.1) < 0.01


def test_describe_columns_are_finite():
    rng = np.random.default_rng(4)
    p = clean.prepare(_split(rng.normal(size=(8, 4, 256)), labels=np.arange(8)))
    df = stats.describe(p)
    cols = stats.feature_columns(df)
    assert len(df) == 8 and {"dskew_c0", "offz_c3", "lmadratio_02", "acfsq8_c1"} <= set(cols)
    assert np.isfinite(df[cols].to_numpy(float)).all()


def test_auc_and_mean_ci():
    assert compare.auc([0, 1], [2, 3]) == 1.0
    assert compare.auc([2, 3], [0, 1]) == 0.0
    assert compare.auc([1, 1], [1, 1]) == 0.5
    m, lo, hi = compare.mean_ci(np.arange(100.0), n_boot=200)
    assert lo < m == 49.5 < hi


def test_paired_delta_and_dispersion_table():
    rng = np.random.default_rng(5)
    y = np.r_[np.zeros(60), np.ones(60)].astype(bool)
    s = rng.normal(size=120) + y
    d, lo, hi = compare.paired_auc_delta(y, s, s, n_boot=200)
    assert d == 0.0 and lo == 0.0 and hi == 0.0
    import pandas as pd

    a = pd.DataFrame({"v": rng.normal(size=500)})
    b = pd.DataFrame({"v": rng.normal(size=500) * 3})  # same centre, 3x spread
    t = compare.dist_table(a, b, ["v"])
    assert abs(t.loc["v", "auc"] - 0.5) < 0.06 and t.loc["v", "ks"] > 0.2
    assert 2.5 < t.loc["v", "sd_ratio"] < 3.5


def test_add_scaled_noise_and_ar_only_regression():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(200, 4, 256)) * 5.0
    noisy = clean.add_scaled_noise(x, c=0.5, seed=0)
    ratio = (noisy - x).std() / (1.4826 * np.median(np.abs(x - np.median(x, -1, keepdims=True))))
    assert abs(ratio - 0.5) < 0.03
    heavy = clean.add_scaled_noise(x, c=0.5, seed=0, df=3.0) - x
    excess_kurt = ((heavy - heavy.mean()) ** 4).mean() / heavy.var() ** 2 - 3
    assert excess_kurt > 3  # t(3) noise is heavy-tailed
    out = stats.lagged_regression(x, target=1, source=0, lags=[], ar=True)
    assert set(out) == {"r2", "a_ar1"} and abs(out["a_ar1"]) < 0.05


@pytest.mark.parametrize("fonttype", ["path", "none"])
def test_one_line_svg_stays_valid_xml(fonttype):
    import base64
    import io
    import xml.etree.ElementTree as ET

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tsclf.eda import plots

    with matplotlib.rc_context({"svg.fonttype": fonttype}):
        fig, axes = plots.grid(1, 2)
        axes[0, 0].plot(np.arange(50.0))
        axes[0, 0].set_title('base64, encoded "x"')  # adversarial text: must survive untouched
        axes[0, 1].imshow(np.eye(4))
        axes[0, 1].scatter([1, 2], [1, 2], rasterized=True)
        buf = io.StringIO()
        fig.savefig(buf, format="svg")
        plt.close(fig)
    one = plots._one_line_svg(buf.getvalue())
    assert "\n" not in one
    ET.fromstring(one.encode())  # well-formed XML
    chunks = [c[: c.index('"')] for c in one.split(";base64,")[1:]]
    assert chunks and all(" " not in c for c in chunks)  # embedded PNGs stay valid base64
    assert all(base64.b64decode(c, validate=True).startswith(b"\x89PNG") for c in chunks)
    if fonttype == "none":
        assert "base64, encoded" in one  # visible text not mangled


def test_setup_notebook_outside_ipython_creates_no_shell():
    from IPython.core.interactiveshell import InteractiveShell

    from tsclf.eda import plots

    was = InteractiveShell.initialized()
    plots.setup_notebook()
    assert InteractiveShell.initialized() == was
