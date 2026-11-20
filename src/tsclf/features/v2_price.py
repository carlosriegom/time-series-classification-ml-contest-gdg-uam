"""Local latency price of a v2 feature specification (training / tooling side, not inference).

``kernel_price`` builds the kernel of ``make_predictor_v2`` with random weights of the right
shape (latency does not depend on their values) and times it on real samples. ``colab_estimate``
turns a local compute difference into the Colab harness latency used by score_hat.
"""

from __future__ import annotations

import time

import numpy as np

from tsclf.features.v2 import make_predictor_v2, n_outputs, v1_spec
from tsclf.inference.runtime import NJIT_OPTS, njit

# Colab harness latency of the delivered v1 path and the local -> Colab factor for compute
# (experiment 20261110-latency-kernel)
T_V1_COLAB_US = 27.77
COMPUTE_FACTOR = 2.0


def kernel_price(spec, hidden: int, X: np.ndarray, sr: np.ndarray, reps: int = 10) -> dict:
    """{n_features, hidden, compute_us, python_call_us, compile_s} on samples ``X`` (n, 4, L)."""
    F = n_outputs(spec)
    rng = np.random.default_rng(0)
    t_compile = time.perf_counter()
    kernel, size = make_predictor_v2(
        spec, rng.normal(size=(F, hidden)), rng.normal(size=hidden),
        rng.normal(size=(hidden, 8)), rng.normal(size=8),
    )  # fmt: skip
    work = np.zeros(size)
    kernel(X[0], float(sr[0]), work)
    t_compile = time.perf_counter() - t_compile

    @njit(**NJIT_OPTS)
    def loop(X, sr, work, reps):
        acc = 0
        for _ in range(reps):
            for s in range(X.shape[0]):
                acc += kernel(X[s], sr[s], work)
        return acc

    loop(X, sr, work, 1)
    n = len(X)
    compute = np.inf
    for _ in range(7):
        t0 = time.perf_counter_ns()
        loop(X, sr, work, reps)
        compute = min(compute, (time.perf_counter_ns() - t0) / 1e3 / (n * reps))
    call = np.inf
    xs, srs = list(X), [float(v) for v in sr]
    for _ in range(5):
        t0 = time.perf_counter_ns()
        for x, r in zip(xs, srs, strict=True):
            kernel(x, r, work)
        call = min(call, (time.perf_counter_ns() - t0) / 1e3 / n)
    return {
        "n_features": F,
        "hidden": hidden,
        "compute_us": float(compute),
        "python_call_us": float(call),
        "compile_s": float(t_compile),
    }


def colab_estimate(spec, hidden: int, X: np.ndarray, sr: np.ndarray, reps: int = 10) -> dict:
    """Price of ``spec`` vs ``v1_spec()`` at H=64 and the Colab harness latency it implies."""
    ref = kernel_price(v1_spec(), 64, X, sr, reps)
    p = kernel_price(spec, hidden, X, sr, reps)
    delta = p["compute_us"] - ref["compute_us"]
    return {
        **p,
        "v1_compute_us": ref["compute_us"],
        "delta_local_us": delta,
        "t_colab_est_us": T_V1_COLAB_US + COMPUTE_FACTOR * delta,
    }
