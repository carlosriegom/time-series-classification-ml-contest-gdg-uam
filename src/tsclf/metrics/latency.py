"""Latency measurement of ``predict`` and a reference suite to calibrate local -> Colab latency.

Every call is timed individually with ``perf_counter_ns``, like the harness worker.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable, Sequence

import numpy as np
from numba import njit

from tsclf.inference.runtime import NJIT_OPTS, nan_safe_mean

_PC = time.perf_counter_ns


def summarize_ns(ns: np.ndarray) -> dict:
    us = np.asarray(ns, dtype=float) / 1e3
    return {
        "n_calls": len(us),
        "mean_us": float(us.mean()),
        "p50_us": float(np.median(us)),
        "p99_us": float(np.percentile(us, 99)),
        "max_us": float(us.max()),
    }


def log_histogram_us(ns: np.ndarray, bins: int = 40) -> dict:
    """Compact log-spaced histogram of per-call latencies (for the run figures).

    Edges span the 0.1 %-99.9 % quantiles of the positive timings; calls outside (including
    0 ns readings of trivial models at the timer resolution) are counted in the end bins, so
    the counts always add up to the number of calls.
    """
    us = np.asarray(ns, dtype=float) / 1e3
    positive = us[us > 0]
    if not len(positive):
        return {"hist_edges_us": [], "hist_counts": []}
    lo, hi = np.quantile(positive, [0.001, 0.999])
    hi = max(hi, lo * 1.01)
    edges = np.geomspace(lo, hi, bins + 1)
    counts, _ = np.histogram(np.clip(us, lo, hi), edges)
    return {"hist_edges_us": np.round(edges, 4).tolist(), "hist_counts": counts.tolist()}


def system_load() -> float | None:
    """1-minute load average, or None where the OS has none (Windows) or it cannot be read."""
    getloadavg = getattr(os, "getloadavg", None)
    if getloadavg is None:
        return None
    try:
        return float(getloadavg()[0])
    except OSError:
        return None


def load_warning(load: float | None, n_cpus: int | None = None) -> bool | None:
    """True if the system was busy enough to inflate a single-thread bench (load > half the
    CPUs); None if the load is unknown. A v0 bench under load 8.7 on 8 CPUs gave 11.6 us
    instead of 7.0 us."""
    if load is None:
        return None
    return load > 0.5 * (n_cpus or os.cpu_count() or 1)


def time_calls(
    fn: Callable,
    inputs: Sequence,
    n_calls: int,
    warmup: int = 200,
    prepare: Callable | None = None,
) -> np.ndarray:
    """Per-call latencies (ns) of ``fn(prepare(inputs[i % len(inputs)]))`` after ``warmup`` calls.

    ``prepare`` runs outside the timed region (e.g. to build a fresh input per call).
    """
    m = len(inputs)
    for i in range(warmup):
        x = inputs[i % m]
        fn(prepare(x) if prepare else x)
    out = np.empty(n_calls, dtype=np.int64)
    for i in range(n_calls):
        x = inputs[i % m]
        if prepare is not None:
            x = prepare(x)
        t0 = _PC()
        fn(x)
        out[i] = _PC() - t0
    return out


def fresh_sample(x):
    """Rebuild a Sample from a new buffer, as the harness worker does before every call."""
    return type(x)(
        np.frombuffer(x.series.tobytes(), dtype=np.float32).reshape(x.series.shape), x.meta
    )


def bench_predict(
    model, samples: Sequence, n_calls: int = 20_000, warmup: int = 200, repeats: int = 5
) -> dict:
    """Latency of ``model.predict`` with harness-like inputs; ``repeats`` independent campaigns.

    Every call gets a freshly built Sample (untimed), the warmup covers every sample at least once,
    and the reported ``mean_us`` is the median of the per-repeat means (``repeat_means_us`` keeps
    them all: pass those to the paired bootstrap). p50/p99/max pool all calls.
    """
    warmup = max(warmup, len(samples))
    runs = [
        time_calls(model.predict, samples, n_calls, warmup if r == 0 else 0, fresh_sample)
        for r in range(repeats)
    ]
    means = [float(r.mean() / 1e3) for r in runs]
    pooled = np.concatenate(runs)
    out = summarize_ns(pooled)
    out.update(log_histogram_us(pooled))
    out.update(
        mean_us=float(np.median(means)),
        pooled_mean_us=out["mean_us"],
        repeat_means_us=means,
        repeat_rel_sd=float(np.std(means, ddof=1) / np.mean(means)) if repeats > 1 else None,
        repeats=repeats,
        calls_per_repeat=n_calls,
    )
    return out


# ---------------------------------------------------------------------- reference suite


def _make_trees(n_trees: int = 100, depth: int = 6, n_features: int = 64, n_classes: int = 8):
    """Random complete binary trees in flat arrays (node i -> children 2i+1, 2i+2)."""
    rng = np.random.default_rng(0)
    n_inner = 2**depth - 1
    feature = rng.integers(0, n_features, size=(n_trees, n_inner)).astype(np.int32)
    threshold = rng.normal(size=(n_trees, n_inner)).astype(np.float32)
    leaf = rng.normal(size=(n_trees, 2**depth, n_classes)).astype(np.float32)
    return feature, threshold, leaf


@njit(**NJIT_OPTS)
def _trees_predict(x, feature, threshold, leaf):
    n_trees, n_inner = feature.shape
    acc = np.zeros(leaf.shape[2], dtype=np.float32)
    for t in range(n_trees):
        i = 0
        while i < n_inner:
            i = 2 * i + 1 if x[feature[t, i]] <= threshold[t, i] else 2 * i + 2
        acc += leaf[t, i - n_inner]
    return np.argmax(acc)


def _empty(x):
    return 0


def reference_suite(n_calls: int = 20_000, repeats: int = 5, warmup: int = 200) -> dict:
    """Median over ``repeats`` of each micro-benchmark (us). Same code locally and in Colab."""
    rng = np.random.default_rng(0)
    series = [rng.normal(size=(4, 256)).astype(np.float32) for _ in range(64)]
    feats = [rng.normal(size=64).astype(np.float32) for _ in range(64)]
    feature, threshold, leaf = _make_trees()
    _trees_predict(feats[0], feature, threshold, leaf)
    nan_safe_mean(series[0])
    tests = {
        "empty_python_call": (_empty, series),
        "numpy_mean_4x256": (np.mean, series),
        "numba_nan_mean_4x256": (nan_safe_mean, series),
        "numba_100_trees_depth6": (lambda f: _trees_predict(f, feature, threshold, leaf), feats),
    }
    out = {}
    for name, (fn, inputs) in tests.items():
        runs = [summarize_ns(time_calls(fn, inputs, n_calls, warmup)) for _ in range(repeats)]
        out[name] = {k: float(np.median([r[k] for r in runs])) for k in runs[0]}
        out[name]["n_calls"] = n_calls
        out[name]["repeats"] = repeats
    return out


# ---------------------------------------------------------------------- environment


def _cpu_name() -> str:
    try:
        if sys.platform == "darwin":
            cmd = ["sysctl", "-n", "machdep.cpu.brand_string"]
            return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
        if sys.platform.startswith("linux"):
            for line in open("/proc/cpuinfo", encoding="utf-8"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def git_sha(cwd: str | None = None) -> str:
    try:
        cmd = ["git", "rev-parse", "HEAD"]
        return subprocess.run(cmd, capture_output=True, text=True, cwd=cwd).stdout.strip()
    except Exception:
        return "unknown"


def machine_id(env: dict | None = None) -> str:
    """Stable, hostname-free id of a machine: ``<os>-<cpu>`` slug, e.g. ``macos-apple-m3``.

    Latency factors (local -> Colab) are per machine: each teammate benchmarks on different
    hardware, so ``env`` (an ``environment_info()`` dict, default: this machine) selects the
    calibration that applies.
    """
    env = environment_info() if env is None else env
    os_name = str(env.get("platform", "unknown")).split("-", 1)[0].lower()
    cpu = re.sub(r"[^a-z0-9]+", "-", str(env.get("cpu", "unknown")).lower()).strip("-")
    return f"{os_name}-{cpu}"[:80]


def local_suite_path(env: dict | None = None):
    """experiments/latency_reference/local_<machine_id>.json (one reference suite per machine)."""
    from tsclf.paths import EXPERIMENTS

    return EXPERIMENTS / "latency_reference" / f"local_{machine_id(env)}.json"


def environment_info() -> dict:
    import numba

    return {  # no hostname: these JSONs are committed to a public repo
        "platform": platform.platform(),
        "cpu": _cpu_name(),
        "n_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")},
    }
