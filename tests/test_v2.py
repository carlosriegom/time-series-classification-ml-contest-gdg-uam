"""Generated v2 kernel: parity with numpy per primitive and with v1, robustness, spec checks."""

import json
from pathlib import Path

import numpy as np
import pytest

from tsclf.features.v1 import N_FEATURES as V1_FEATURES
from tsclf.features.v1 import TMP_SIZE, features_fast, fill_fast
from tsclf.features.v2 import (
    AUX_SHAPE,
    LENGTH,
    MR_INDICES,
    N_CH,
    SpecError,
    buf_rows,
    fill_channel,
    generate_source,
    make_features,
    make_predictor_v2,
    n_outputs,
    normalize_spec,
    spec_hash,
    v1_spec,
    zscore_batch,
)
from tsclf.inference.load import build_kernel
from tsclf.inference.mlp_v1 import make_predictor, work_size

pytestmark = pytest.mark.fast
REPO = Path(__file__).resolve().parents[1]
L = LENGTH


# ----------------------------------------------------------------------------- inputs


def smooth(seed=0, scale=0.3):
    rng = np.random.default_rng(seed)
    return (np.cumsum(rng.normal(size=(N_CH, L)), axis=1) * scale).astype(np.float32)


def sawtooth(seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(L)
    rows = [(t * (0.03 + 0.01 * c) + rng.uniform()) % 1.0 for c in range(N_CH)]
    return (np.array(rows) + 0.02 * rng.normal(size=(N_CH, L))).astype(np.float32)


def clean_inputs():
    rng = np.random.default_rng(3)
    xs = [rng.normal(size=(N_CH, L)).astype(np.float32) for _ in range(5)]
    return xs + [smooth(s) for s in range(5)] + [sawtooth(s) for s in range(5)]


def odd_inputs():
    rng = np.random.default_rng(11)
    xs = clean_inputs()
    for s in range(25):
        x = smooth(100 + s, scale=0.1 * (1 + s % 5))
        for _ in range(rng.integers(0, 4)):
            c, a = rng.integers(N_CH), rng.integers(0, L)
            x[c, a : a + rng.integers(1, 60)] = np.nan
        if s % 3 == 0:
            x[rng.integers(N_CH), 0:5] = np.nan
        if s % 4 == 0:
            x[rng.integers(N_CH), -7:] = np.nan
        if s % 5 == 0:
            x[rng.integers(N_CH), rng.integers(L)] = np.inf * (-1) ** s
        for _ in range(rng.integers(0, 3)):
            x[rng.integers(N_CH), rng.integers(L)] += 80.0 * (-1) ** s
        xs.append(x)
    base = smooth(7)
    one_valid = np.full_like(base, np.nan)
    one_valid[:, 100] = 1.0
    xs += [np.full_like(base, np.nan), np.full_like(base, np.inf), np.zeros_like(base)]
    xs += [np.full_like(base, 7.0), one_valid, base * 1e6, base * 1e30, base * 1e-30]
    return xs


# ----------------------------------------------------------------------------- numpy twin


def z_of(x):
    """Cleaned + z-normalised channels, as the kernel computes them (clean inputs only)."""
    buf = np.empty((N_CH, L))
    fill_fast(x, buf)
    m = buf.mean(1, keepdims=True)
    sd = buf.std(1, keepdims=True)
    inv = np.where(sd > 1e-9, 1.0 / np.where(sd > 1e-9, sd, 1.0), 0.0)
    return (buf - m) * inv, np.log(sd[:, 0] + 1e-6)


def std_diff(zc):
    d = np.diff(zc)
    sd = d.std()
    return (d - d.mean()) / sd if sd > 1e-9 else np.zeros_like(d)


def ppv(zc, k, d, padded, bias):
    a, b, c = MR_INDICES[k]
    xp = np.concatenate([np.zeros(4 * d), zc, np.zeros(4 * d)])
    C = np.array(
        [
            -sum(xp[t + 4 * d + (i - 4) * d] for i in range(9))
            + 3 * sum(xp[t + 4 * d + (i - 4) * d] for i in (a, b, c))
            for t in range(L)
        ]
    )
    if not padded:
        C = C[4 * d : L - 4 * d]
    return np.mean(C > bias)


def _source(z0, z1):
    """Virtual channel s01 (tests/test_v2_source.py ``source``, research reference)."""
    s = z0 + z1
    s = s - s.mean()
    sd = np.sqrt((s * s).mean())
    return s / sd if sd > 1e-12 else np.zeros_like(s)


def _volwin(s, ws=(8, 16, 32)):
    out = []
    for w in ws:
        e = (s[: len(s) // w * w].reshape(-1, w) ** 2).mean(-1)
        out.append(float(e.std() / max(e.mean(), 1e-12)))
    out.append(float(np.log((e.max() + 1e-3) / (e.min() + 1e-3))))
    return out


def _env(s, w=3):
    m = np.convolve(s, np.ones(w) / w, mode="valid")
    u, v = m[1:-1], m[2:] - m[:-2]
    u = (u - u.mean()) / max(u.std(), 1e-12)
    v = (v - v.mean()) / max(v.std(), 1e-12)
    r = u * u + v * v
    mr = max(r.mean(), 1e-12)
    return [float(np.sqrt(r).mean() / np.sqrt(mr)), float(r.std() / mr)]


def _envacf(s, lags, w=3):
    m = np.convolve(s, np.ones(w) / w, mode="valid")
    u, v = m[1:-1], m[2:] - m[:-2]
    u = (u - u.mean()) / max(u.std(), 1e-12)
    v = (v - v.mean()) / max(v.std(), 1e-12)
    r = u * u + v * v
    r = r - r.mean()
    den = max((r * r).sum(), 1e-12)
    return [float((r[:-k] * r[k:]).sum() / den) for k in lags]


def reference(x, sr, spec):
    z, ls = z_of(x)
    out = []
    for p in normalize_spec(spec):
        op = p["op"]
        for c in p.get("ch", []):
            zc = _source(z[0], z[1]) if c == "s01" else z[c]
            if op == "volwin":
                out += _volwin(zc)
            elif op == "env":
                out += _env(zc)
            elif op == "c3":
                for k in p["lags"]:
                    u = zc[max(0, -k) : L - max(0, k)]
                    v = zc[max(0, k) : L - max(0, -k)]
                    out.append(float((u * u * v).mean()))
            elif op == "envacf":
                out += _envacf(zc, p["lags"])
            elif op == "rel_logstd":
                out.append(ls[c] - np.mean(ls[p["ref_ch"]]))
            elif op == "moments":
                out += [np.mean(zc**3), np.mean(zc**4) - 3.0]
            elif op == "zcr":
                out.append(np.mean((zc[1:] > 0) != (zc[:-1] > 0)))
            elif op == "ddstd":
                out.append(np.sqrt(np.mean(np.diff(zc) ** 2)))
            elif op == "acf":
                out += [np.sum(zc[:-lag] * zc[lag:]) / L for lag in p["lags"]]
            elif op == "diffmom":
                d = np.diff(zc)
                dc = d - d.mean()
                out += [
                    np.mean(dc**3) / np.mean(dc**2) ** 1.5,
                    np.mean(dc**4) / np.mean(dc**2) ** 2 - 3.0,
                    np.mean(d**3) / np.mean(d**2) ** 1.5,
                ]
            elif op == "trev":
                d = zc[p["lag"] :] - zc[: -p["lag"]]
                out.append(np.mean(d**3) / np.mean(d**2) ** 1.5)
            elif op == "acfsq":
                q = zc**2 - 1.0
                k = p["lag"]
                vq = np.mean(zc**4) - 1.0  # <= 0 only for a constant channel: v1 gives 0
                out.append(np.sum(q[:-k] * q[k:]) / (L * vq) if vq > 1e-12 else 0.0)
            elif op == "dacf":
                dz = std_diff(zc)
                out += [np.sum(dz[:-lag] * dz[lag:]) / (L - 1) for lag in p["lags"]]
            elif op == "conv_relu_mean":
                d, st = p["dilation"], p["stride"]
                starts = np.arange(0, L - 8 * d, st)
                v = p["bias"] + sum(w * zc[starts + k * d] for k, w in enumerate(p["taps"]))
                out.append(np.mean(np.maximum(v, 0.0)))
            elif op == "minirocket":
                out += [ppv(zc, k, p["dilation"], pad, b) for k, pad, b in p["cols"]]
        if op == "corr":
            out += [np.mean(z[i] * z[j]) for i, j in p["pairs"]]
        elif op == "dcorr":
            out += [np.mean(std_diff(z[i]) * std_diff(z[j])) for i, j in p["pairs"]]
        elif op == "sample_rate":
            out.append(sr)
    return np.array(out)


def run(spec, x, sr=2.0):
    fn, n = make_features(spec)
    buf, dz, out = np.empty((buf_rows(spec), L)), np.empty(AUX_SHAPE), np.full(n, -99.0)
    fn(np.asarray(x, dtype=np.float32), sr, buf, dz, out)
    return out


ALL_OPS = [
    {"op": "rel_logstd", "ch": [0, 2], "ref_ch": [0, 1]},
    {"op": "moments", "ch": [1, 3]},
    {"op": "zcr", "ch": [0]},
    {"op": "ddstd", "ch": [2]},
    {"op": "acf", "ch": [0, 1], "lags": [1, 5, 40]},
    {"op": "diffmom", "ch": [1]},
    {"op": "trev", "ch": [0, 1], "lag": 2},
    {"op": "trev", "ch": [0], "lag": 6},
    {"op": "acfsq", "ch": [1], "lag": 4},
    {"op": "corr", "pairs": [[0, 3], [1, 2]]},
    {"op": "dcorr", "pairs": [[0, 1], [2, 3]]},
    {"op": "dacf", "ch": [0], "lags": [1, 3]},
    {"op": "minirocket", "ch": [0, 1], "dilation": 4, "cols": [[17, True, 0.3], [5, False, -0.2]]},
    {"op": "minirocket", "ch": [1], "dilation": 31, "cols": [[83, True, 0.0], [0, False, 1.1]]},
    {
        "op": "conv_relu_mean",
        "ch": [0, 1],
        "dilation": 1,
        "taps": [0.3, -0.1, 0.25, 0.0, -0.4, 0.2, 0.1, -0.05, 0.15],
        "bias": 0.1,
    },
    {
        "op": "conv_relu_mean",
        "ch": [1],
        "dilation": 4,
        "taps": [-0.2, 0.5, 0.1, -0.3, 0.0, 0.0, 0.4, -0.1, 0.2],
        "bias": -0.3,
        "stride": 2,
    },
    {
        "op": "conv_relu_mean",
        "ch": [0],
        "dilation": 31,
        "taps": [0.3, -0.1, 0.25, 0.0, -0.4, 0.2, 0.1, -0.05, 0.15],
        "bias": 0.0,
        "stride": 3,
    },
    {"op": "sample_rate"},
]


# ----------------------------------------------------------------------------- tests


def test_fill_channel_is_fill_fast():
    ref, one = np.empty((N_CH, L)), np.empty((N_CH, L))
    for x in odd_inputs():
        fill_fast(x, ref)
        for c in range(N_CH):
            fill_channel(x, c, one)
        np.testing.assert_array_equal(one, ref)


def test_every_primitive_matches_numpy():
    assert n_outputs(ALL_OPS) == len(reference(clean_inputs()[0], 2.0, ALL_OPS))
    with np.errstate(all="ignore"):
        for x in odd_inputs():  # clean inputs first, then NaN gaps, spikes, inf, constants
            ref = reference(x, 2.0, ALL_OPS)
            ref[~np.isfinite(ref)] = 0.0  # the kernel's last line of defence
            np.testing.assert_allclose(run(ALL_OPS, x), ref, rtol=1e-9, atol=1e-9)


def test_zscore_batch_is_what_the_kernel_reads():
    xs = np.stack(odd_inputs()[:20])
    Z = zscore_batch(xs)
    for x, z in zip(xs, Z, strict=True):
        np.testing.assert_allclose(z, z_of(x)[0], rtol=1e-12, atol=1e-12)


def test_v1_spec_reproduces_v1_features():
    spec = v1_spec()
    assert n_outputs(spec) == V1_FEATURES
    buf, tmp, ref = np.empty((N_CH, L)), np.empty(TMP_SIZE), np.empty(V1_FEATURES)
    for x in odd_inputs():
        features_fast(x, 2.0, buf, ref, tmp)
        np.testing.assert_allclose(run(spec, x), ref, rtol=1e-12, atol=1e-12)


def test_v1_spec_predictor_decides_like_the_delivered_kernel():
    w = np.load(REPO / "artifacts" / "v1" / "weights.npz")
    v1 = make_predictor(w["W1"], w["b1"], w["W2"], w["b2"], float32_weights=True)
    v2, size = make_predictor_v2(v1_spec(), w["W1"], w["b1"], w["W2"], w["b2"])
    w1, w2 = np.zeros(work_size(w["W1"].shape[1], w["W2"].shape[1])), np.zeros(size)
    rng = np.random.default_rng(0)
    xs = odd_inputs() + [smooth(500 + s, scale=rng.uniform(0.05, 3)) for s in range(200)]
    for i, x in enumerate(xs):
        sr = 1.0 + i % 2
        got = v2(x, sr, w2)
        assert type(got) is int and got == v1(x, sr, w1)
    assert v2(xs[0], np.nan, w2) == v1(xs[0], np.nan, w1)


@pytest.mark.skipif(not (REPO / "data" / "val_shifted.npz").exists(), reason="data/ not built")
def test_v1_spec_predictor_on_real_samples():
    from competition_api import load_dataset

    ds = load_dataset(REPO / "data" / "val_shifted.npz")
    w = np.load(REPO / "artifacts" / "v1" / "weights.npz")
    v1 = make_predictor(w["W1"], w["b1"], w["W2"], w["b2"], float32_weights=True)
    v2, size = make_predictor_v2(v1_spec(), w["W1"], w["b1"], w["W2"], w["b2"])
    w1, w2 = np.zeros(work_size(w["W1"].shape[1], w["W2"].shape[1])), np.zeros(size)
    idx = np.random.default_rng(0).permutation(len(ds))[:3000]
    sr = np.asarray(ds.meta["sample_rate"], dtype=float)
    for j in idx:
        x = np.asarray(ds.series[j])
        assert v2(x, sr[j], w2) == v1(x, sr[j], w1)


@pytest.mark.robustness
def test_degenerate_inputs_give_finite_outputs():
    for x in odd_inputs():
        out = run(ALL_OPS, x)
        assert np.isfinite(out).all() and (out != -99.0).all()


def test_empty_primitives_generate_nothing():
    spec = [
        {"op": "moments", "ch": []},
        {"op": "acf", "ch": [0], "lags": []},
        {"op": "corr", "pairs": []},
        {"op": "minirocket", "ch": [1], "dilation": 2, "cols": []},
        {"op": "fill", "ch": [3]},
        {"op": "sample_rate"},
    ]
    assert n_outputs(spec) == 1
    assert run(spec, smooth(1), sr=1.0).tolist() == [1.0]
    source, _ = generate_source(spec)
    assert "fill_channel" not in source and "for t" not in source  # no dead work


@pytest.mark.parametrize(
    "bad",
    [
        [{"op": "bandpower", "ch": [0], "bins": [3]}],
        [{"op": "acf", "ch": [0]}],
        [{"op": "acf", "ch": [0], "lags": [0]}],
        [{"op": "acf", "ch": [4], "lags": [1]}],
        [{"op": "moments", "ch": [0], "extra": 1}],
        [{"op": "corr", "pairs": [[1, 1]]}],
        [{"op": "corr", "pairs": [[0, 1, 2]]}],
        [{"op": "minirocket", "ch": [0], "dilation": 32, "cols": [[1, True, 0.0]]}],
        [{"op": "minirocket", "ch": [0], "dilation": 2, "cols": [[84, True, 0.0]]}],
        [{"op": "minirocket", "ch": [0], "dilation": 2, "cols": [[3, 1, 0.0]]}],
        [{"op": "rel_logstd", "ch": [0], "ref_ch": []}],
        {"op": "sample_rate"},
    ],
)
def test_invalid_specs_are_rejected(bad):
    with pytest.raises(SpecError):
        make_features(bad)


def test_spec_hash_is_canonical():
    a = [{"op": "acf", "ch": [0], "lags": [1, 2]}]
    b = json.loads(json.dumps([{"lags": (1, 2), "ch": [0], "op": "acf"}]))
    assert spec_hash(a) == spec_hash(b) != spec_hash([{"op": "acf", "ch": [0], "lags": [2, 1]}])


def test_loader_builds_v1_and_v2_and_rejects_mismatches():
    w = np.load(REPO / "artifacts" / "v1" / "weights.npz")
    x = smooth(4)
    k1, wk1 = build_kernel({"model": "v1"}, w)
    k1b, wk1b = build_kernel({"features": "v1"}, w)  # what train_v1.py writes
    assert k1b(x, 1.0, wk1b) == k1(x, 1.0, wk1)
    with pytest.raises(SpecError):
        build_kernel({"features": "v3"}, w)
    k2, wk2 = build_kernel({"features": v1_spec(), "features_hash": spec_hash(v1_spec())}, w)
    assert k1(x, 1.0, wk1) == k2(x, 1.0, wk2)
    with pytest.raises(SpecError):
        build_kernel({"features": v1_spec(), "features_hash": "0" * 64}, w)
    with pytest.raises(SpecError):  # the hash is required
        build_kernel({"features": v1_spec()}, w)
    short = v1_spec()[:-1]
    with pytest.raises(SpecError):  # 76 features for a 77-input network
        build_kernel({"features": short, "features_hash": spec_hash(short)}, w)


@pytest.mark.slow
def test_large_minirocket_spec_compiles_well_within_the_setup_budget():
    """4 channels x 3 dilations x 21 columns (half padded): 252 MiniRocket outputs."""
    import time

    rng = np.random.default_rng(0)
    spec = [
        {
            "op": "minirocket",
            "ch": [0, 1, 2, 3],
            "dilation": d,
            "cols": [[int(k), bool(k % 2), float(rng.normal())] for k in range(0, 84, 4)],
        }
        for d in (1, 4, 16)
    ]
    t0 = time.perf_counter()
    out = run(spec, smooth(2))
    assert time.perf_counter() - t0 < 30.0  # setup limit is 120 s, Colab is slower than a laptop
    assert out.shape == (252,) and np.isfinite(out).all()


def test_output_layer_sits_in_the_last_slots_of_work_for_logits():
    """model.logits() reads the class scores from work[-n_classes:] (evaluation-side contract)."""
    w = np.load(REPO / "artifacts" / "v1" / "weights.npz")
    K = w["W2"].shape[1]
    configs = [{"features": "v1"}, {"features": v1_spec(), "features_hash": spec_hash(v1_spec())}]
    for config in configs:
        kernel, work = build_kernel(config, w)
        for i, x in enumerate(odd_inputs()[:20]):
            pred = kernel(x, 1.0 + i % 2, work)
            scores = work[-K:]
            assert np.isfinite(scores).all() and int(np.argmax(scores)) == pred


def test_delivered_model_is_the_numpy_policy_of_its_specification():
    """artifacts/current = a v2 artifact: model.py decides as numpy features + numpy MLP."""
    import os

    from tsclf.modelio import load_model

    art = REPO / "artifacts" / "current"
    config = json.loads((art / "config.json").read_text(encoding="utf-8"))
    w = np.load(art / "weights.npz")
    spec = config["features"]
    assert isinstance(spec, list) and config["features_hash"] == spec_hash(spec)
    assert n_outputs(spec) == w["W1"].shape[0] == config["n_features"]
    for name in ("W1", "W2"):  # model.py stores them as float32: exact by construction
        assert np.array_equal(w[name].astype(np.float32).astype(np.float64), w[name])
    cwd = Path.cwd()
    try:
        model = load_model(REPO / "model.py")
    finally:
        os.chdir(cwd)
    from types import SimpleNamespace

    with np.errstate(all="ignore"):
        for i, x in enumerate(odd_inputs()):
            sr = 1.0 + i % 2
            f = reference(x, sr, spec)
            f[~np.isfinite(f)] = 0.0
            scores = np.maximum(f @ w["W1"] + w["b1"], 0.0) @ w["W2"] + w["b2"]
            got = model.predict(SimpleNamespace(series=x, meta={"sample_rate": sr}))
            assert got == int(np.argmax(scores)), i


@pytest.mark.skipif(not (REPO / "data" / "val_shifted.npz").exists(), reason="data/ not built")
def test_delivered_model_on_real_rows_matches_the_numpy_reference():
    """Random val_shifted rows (the file is sorted by label): model.py == numpy reference policy."""
    import os
    from types import SimpleNamespace

    from competition_api import load_dataset

    from tsclf.modelio import load_model

    art = REPO / "artifacts" / "current"
    spec = json.loads((art / "config.json").read_text(encoding="utf-8"))["features"]
    w = np.load(art / "weights.npz")
    ds = load_dataset(REPO / "data" / "val_shifted.npz")
    cwd = Path.cwd()
    try:
        model = load_model(REPO / "model.py")
    finally:
        os.chdir(cwd)
    for j in np.random.default_rng(1).permutation(len(ds))[:300]:
        x = np.asarray(ds.series[j])
        sr = float(ds.meta["sample_rate"][j])
        with np.errstate(all="ignore"):
            f = reference(x, sr, spec)
        f[~np.isfinite(f)] = 0.0
        scores = np.maximum(f @ w["W1"] + w["b1"], 0.0) @ w["W2"] + w["b2"]
        assert model.predict(SimpleNamespace(series=x, meta={"sample_rate": sr})) == int(
            np.argmax(scores)
        ), j


def test_compile_time_length_gives_the_same_features():
    """L as a literal (default) vs read from the input (kernel before 20261111-v2-minirocket-b)."""
    spec = ALL_OPS
    a, n = make_features(spec)
    src_old, _ = generate_source(spec, const_length=False)
    assert "L = series.shape[1]" in src_old and "L = 256" in generate_source(spec)[0]
    from tsclf.features.v2 import _compile

    b = _compile(src_old, "features")
    buf, dz = np.empty((N_CH, L)), np.empty(AUX_SHAPE)
    for i, x in enumerate(odd_inputs()):
        oa, ob = np.empty(n), np.empty(n)
        a(x, 1.0 + i % 2, buf, dz, oa)
        b(x, 1.0 + i % 2, buf, dz, ob)
        np.testing.assert_allclose(oa, ob, rtol=1e-12, atol=1e-12)


def test_conv_relu_mean_matches_torch_conv1d():
    """``conv_relu_mean``: PyTorch Conv1d semantics, mean of ReLU over outputs."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(9)
    for d, st in ((1, 1), (2, 2), (4, 1), (16, 2), (31, 1), (31, 8), (5, 3), (1, 8)):
        taps, bias = rng.normal(size=9).round(4).tolist(), float(rng.normal())
        spec = [{"op": "conv_relu_mean", "ch": [0, 1], "dilation": d, "taps": taps, "bias": bias,
                 "stride": st}]  # fmt: skip
        for x in clean_inputs()[:6]:
            z = torch.tensor(z_of(x)[0][:2, None, :])  # (2 channels, 1, L)
            w = torch.tensor(np.asarray(taps, dtype=np.float64)).view(1, 1, 9)
            b = torch.tensor([bias], dtype=torch.float64)
            conv = torch.nn.functional.conv1d(z, w, b, stride=st, dilation=d)
            ref = torch.relu(conv).mean(-1).flatten().numpy()
            np.testing.assert_allclose(run(spec, x), ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(
    "bad",
    [
        {"taps": [0.1] * 8},
        {"taps": [0.1] * 8 + [float("nan")]},
        {"bias": float("inf")},
        {"bias": "x"},
        {"taps": ["a"] * 9},
        {"stride": 0},
        {"dilation": 32},
    ],
)
def test_conv_relu_mean_rejects_bad_parameters(bad):
    op = {"op": "conv_relu_mean", "ch": [0], "dilation": 1, "taps": [0.1] * 9, "bias": 0.0, **bad}
    with pytest.raises(SpecError):
        make_features([op])


def test_stride2_conv_filters_are_fused_and_keep_their_output_positions():
    """Same (channels, dilation, stride >= 2) filters share one loop even when not adjacent."""
    rng = np.random.default_rng(4)

    def f(ch, d, st):
        taps = rng.normal(size=9).round(3).tolist()
        op = {"op": "conv_relu_mean", "ch": ch, "dilation": d, "stride": st}
        return {**op, "taps": taps, "bias": float(rng.normal())}

    spec = [f([0], 1, 2), f([0], 2, 2), {"op": "zcr", "ch": [1]}, f([0], 1, 2), f([1], 1, 2)]
    spec += [f([0, 1], 4, 2), f([0, 1], 4, 2), f([0], 1, 1), f([0], 1, 1), {"op": "sample_rate"}]
    source, _ = generate_source(spec)
    assert source.count("for t in range(0, L - 8, 2):") == 2  # ch0 d1 (fused) + ch1 d1
    assert source.count("for t in range(0, L - 32, 2):") == 2  # d4 group, one loop per channel
    assert source.count("for t in range(0, L - 8, 1):") == 2  # stride 1: never fused
    with np.errstate(all="ignore"):
        for x in odd_inputs():
            ref = reference(x, 2.0, spec)
            ref[~np.isfinite(ref)] = 0.0
            np.testing.assert_allclose(run(spec, x), ref, rtol=1e-9, atol=1e-9)


def test_conv_fusion_groups_are_capped_at_the_measured_size():
    rng = np.random.default_rng(5)
    op = {"op": "conv_relu_mean", "ch": [0], "dilation": 1, "stride": 2, "bias": 0.0}
    spec = [{**op, "taps": rng.normal(size=9).round(3).tolist()} for _ in range(10)]
    source, _ = generate_source(spec)
    assert source.count("for t in range(0, L - 8, 2):") == 3  # 4 + 4 + 2
    np.testing.assert_allclose(run(spec, smooth(3)), reference(smooth(3), 2.0, spec), rtol=1e-9)


@pytest.mark.fast
def test_delivered_artifact_declares_the_timed_kernel():
    """The Colab A/Bs adopted the delivered model on these kernel options (compact: 769606c,
    adf9f0a; + chan_loops + fuse_more: a879b4b; + fast_repair: 68d2413): a retrain that drops
    ``kernel_options`` would silently ship a slower kernel (same decisions, worse latency)."""
    config = json.loads(
        (REPO / "artifacts" / "current" / "config.json").read_text(encoding="utf-8")
    )
    assert config.get("kernel_options") == {
        "fast_fill": True,
        "fuse_lags": True,
        "chan_loops": True,
        "fuse_more": True,
        "fast_repair": True,
    }
