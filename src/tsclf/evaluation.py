"""In-process evaluation: predictions on a dataset -> per-class rates, score_hat and CI."""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np

from tsclf.metrics.score import (
    N_CLASSES,
    N_MAX_DEFAULT,
    bootstrap_score_hat_ci,
    class_rates,
    class_terms,
    confusion_from_predictions,
    latency_point,
)
from tsclf.paths import DATA, EXPERIMENTS

FAILED = -2  # prediction code for exceptions / invalid outputs (a "failed" column)


def predict_dataset(model, ds) -> np.ndarray:
    """Call ``model.predict`` on every row like the harness would (failures -> FAILED)."""
    out = np.empty(len(ds), dtype=np.int64)
    for j in range(len(ds)):
        try:
            y = model.predict(ds[j])
        except Exception:
            y = FAILED
        valid = isinstance(y, (int, np.integer)) and not isinstance(y, (bool, np.bool_))
        out[j] = int(y) if valid else FAILED
    return out


def logits_dataset(model, ds) -> np.ndarray | None:
    """Per-sample class scores ``(n, 8)`` float32 from the OPTIONAL ``model.logits(x)``.

    Training/evaluation-side contract shared by every model of the repo: the harness never calls
    it, so it is not on the timed path. ``None`` if the model has no ``logits`` method; a row
    whose call fails or returns a wrong shape is NaN.
    """
    fn = getattr(model, "logits", None)
    if not callable(fn):
        return None
    out = np.full((len(ds), N_CLASSES), np.nan, dtype=np.float32)
    for j in range(len(ds)):
        try:
            v = np.asarray(fn(ds[j]), dtype=np.float32).reshape(-1)
        except Exception:
            continue
        if v.shape == (N_CLASSES,):
            out[j] = v
    return out


def colab_factor(machine: str | None = None) -> tuple[float, float, bool]:
    """(factor, log_sd, calibrated) of ``machine`` (default: this one) -> Colab bench latency.

    experiments/colab_latency_factor.json keeps one entry per machine (scripts/colab_factor.py):
    a factor measured on other hardware does not apply here. Falls back to 1.0 with a warning
    if this machine has not been calibrated yet (``make bench-suite`` + colab_factor.py).

    If the entry has ``factor_model`` (Colab bench / local bench of the delivered ``predict``
    path itself, same commit), it is used instead of the reference-suite ``factor``: the suite
    kernels turned out not to scale like our model (experiment 20261110-latency-wrapper).
    """
    from tsclf.metrics.latency import machine_id

    machine = machine or machine_id()
    path = EXPERIMENTS / "colab_latency_factor.json"
    if path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        entry = d.get("machines", {}).get(machine)
        if entry is not None and entry.get("factor_model"):
            return float(entry["factor_model"]), float(entry.get("factor_model_log_sd", 0.15)), True
        if entry is not None:
            return float(entry["factor"]), float(entry.get("log_sd") or 0.0), True
    warnings.warn(
        f"no local->Colab factor for machine {machine!r} in experiments/colab_latency_factor."
        "json: using f_Colab = 1.0 (UNCALIBRATED). Run `make bench-suite` and "
        "scripts/colab_factor.py",
        stacklevel=2,
    )
    return 1.0, 0.0, False


def harness_ratio(t_bench_us: float, where: str) -> dict | None:
    """Harness/bench latency ratio at bench latency ``t_bench_us`` measured on ``where``.

    ``where`` = "colab" reads experiments/harness_latency_factor_colab.json (bench and harness
    on Colab; ``t_bench_us`` must then be a COLAB bench latency), "local" reads
    experiments/harness_latency_factor.json. Interpolated in log(t_bench) and held constant
    outside the measured range (flagged ``extrapolated``). None if the file does not exist.
    """
    name = (
        "harness_latency_factor_colab.json" if where == "colab" else "harness_latency_factor.json"
    )
    path = EXPERIMENTS / name
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    xs, ys = np.log(np.asarray(d["bench_us"])), np.asarray(d["ratio"])
    ratio = float(np.interp(np.log(t_bench_us), xs, ys))
    lo, hi = d["valid_bench_range_us"]
    # extra harness cost in absolute us at the measured points (the "additive" reading)
    extra = float(np.interp(np.log(t_bench_us), xs, np.exp(xs) * (ys - 1.0)))
    return {
        "ratio": ratio,
        "extra_us": extra,
        "source": where,
        "extrapolated": not lo <= t_bench_us <= hi,
    }


def colab_latency(bench_mean_us: float, bench_repeat_means_us, machine: str | None = None) -> dict:
    """Estimated Colab harness latency from raw local bench numbers, with the CURRENT calibrations.

    t_colab_harness = t_bench_local * f_Colab(machine) * r_harness, where r_harness is the
    harness/bench ratio measured IN COLAB at the predicted Colab bench latency (the local ratio
    is only a fallback: Colab runs the producers on the same 2 vCPUs and its ratio is larger).
    Always recomputed from the raw bench (never stored pre-scaled), so runs measured before and
    after a calibration stay comparable.
    """
    f_colab, log_sd, colab_ok = colab_factor(machine)
    t_colab_bench = bench_mean_us * f_colab
    h = harness_ratio(t_colab_bench, "colab") or harness_ratio(bench_mean_us, "local")
    if h is None:
        warnings.warn("no harness latency calibration found: ratio 1.0", stacklevel=2)
        h = {"ratio": 1.0, "extra_us": 0.0, "source": None, "extrapolated": False}
    scale = h["ratio"] * f_colab / 1e6
    # Alternative reading when extrapolating: the extra harness cost is a fixed number of us
    # (not proportional). An alternative reading, not a bracket: both inherit the error of f_Colab.
    t_additive_s = (t_colab_bench + h["extra_us"]) / 1e6
    return {
        "t_point_s": bench_mean_us * scale,
        "t_point_additive_s": t_additive_s,
        "t_repeats_s": np.asarray(bench_repeat_means_us, dtype=float) * scale,
        "log_sd": log_sd,
        "harness_ratio": h["ratio"],
        "harness_ratio_source": h["source"],
        "harness_calibrated": h["source"] is not None,
        "harness_extrapolated": h["extrapolated"],
        "colab_factor": f_colab,
        "colab_calibrated": colab_ok,
    }


def data_versions() -> dict[str, str]:
    """Content hash of the evaluation files (a run is only comparable with runs on the same data).

    Hashes the arrays, not the file bytes: ``np.savez`` stamps the zip entries with the write
    time, so byte hashes differ for identical data regenerated on another machine (or later).
    """
    names = ("val_shifted.npz", "val.npz", "splits.npz", "test_demo.npz")
    return {f: npz_content_sha256(DATA / f) or "missing" for f in names}


def npz_content_sha256(path: Path) -> str | None:
    """sha256 over (name, dtype, shape, bytes) of every array in an .npz, in sorted name order."""
    if not path.exists():
        return None
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as z:
        for name in sorted(z.files):
            a = np.ascontiguousarray(z[name])
            h.update(f"{name}|{a.dtype.str}|{a.shape}|".encode())
            h.update(a.tobytes())
    return h.hexdigest()


def n_max() -> float:
    """Upper bound on samples per run (speed of light; default: the harness 10M cap).

    It is an UPPER BOUND measured with the file producer: the official generator can only add
    overhead. See ``n_max_scenarios`` for the pessimistic values reported alongside.
    """
    path = EXPERIMENTS / "speed_of_light.json"
    if path.exists():
        return float(json.loads(path.read_text(encoding="utf-8")).get("n_max", N_MAX_DEFAULT))
    return float(N_MAX_DEFAULT)


def n_max_scenarios() -> dict[str, float]:
    path = EXPERIMENTS / "speed_of_light.json"
    if path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        return {k: float(v) for k, v in d.get("n_max_scenarios", {"cap": d["n_max"]}).items()}
    return {"cap": float(N_MAX_DEFAULT)}


def dataset_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    t_bar_s: float | np.ndarray,
    n_boot: int = 2000,
    latency_rel_sd: float = 0.0,
    nmax: float | None = None,
) -> dict:
    """Metrics of one dataset. ``t_bar_s``: latency (s) or repeated benchmark means."""
    nmax = n_max() if nmax is None else nmax
    cm = confusion_from_predictions(y_true, y_pred)
    a, e = class_rates(cm)
    T = class_terms(a, e, latency_point(t_bar_s), nmax)
    ci = bootstrap_score_hat_ci(
        y_true, y_pred, t_bar_s, n_boot=n_boot, n_max=nmax, latency_rel_sd=latency_rel_sd
    )
    return {
        "n": len(y_true),
        "score_hat": ci["score_hat"],
        "score_hat_ci": [ci["ci_low"], ci["ci_high"]],
        "accuracy": float(np.mean(y_pred == y_true)),
        "a_k": a.round(5).tolist(),
        "e_k": e.round(5).tolist(),
        "T_k": T.round(4).tolist(),
        "min_class_acc": float(a.min()),
        "min_T_k": float(T.min()),
        "n_failed": int(np.sum(y_pred == FAILED)),
        "n_abstain": int(np.sum(y_pred == -1)),
        "confusion": cm.tolist(),
    }


class IncomparableRuns(ValueError):
    pass


def compare_runs(
    path_a: Path, path_b: Path, dataset: str = "val_shifted", n_boot: int = 5000, seed: int = 0
) -> dict:
    """Paired bootstrap of B - A from two experiments/preds/<id>.npz files.

    Refuses runs evaluated on different data (val_shifted / splits hashes) or benched on different
    machines, and rescales both raw bench latencies with the CURRENT harness and Colab
    calibrations. Reports the delta for every
    N_max scenario; the verdict is FRAGILE if it changes between scenarios.
    """
    from tsclf.metrics.score import paired_bootstrap_delta

    a, b = np.load(path_a), np.load(path_b)
    if "data_versions" not in a or "data_versions" not in b:
        raise IncomparableRuns("a preds file has no data_versions: re-register the run")
    va, vb = (json.loads(str(d["data_versions"])) for d in (a, b))
    for f in ("val_shifted.npz", "splits.npz"):
        if va.get(f, "missing") == "missing" or va.get(f) != vb.get(f):
            raise IncomparableRuns(f"{f} differs or is unknown: re-evaluate both on the same data")
    y_a, y_b = a[f"y_true__{dataset}"], b[f"y_true__{dataset}"]
    if not np.array_equal(y_a, y_b):
        raise IncomparableRuns("labels differ between the runs")
    ma, mb = (str(d["machine"]) if "machine" in d else None for d in (a, b))
    la = colab_latency(float(a["bench_mean_us"]), a["bench_repeat_means_us"], ma)
    lb = colab_latency(float(b["bench_mean_us"]), b["bench_repeat_means_us"], mb)
    if ma != mb:
        # The latency noise model shares one f_Colab draw between A and B; across machines the
        # two factors carry independent errors (log_sd ~0.2-0.45), which would turn calibration
        # noise into a significant "improvement".
        raise IncomparableRuns(
            f"benched on different machines ({ma} vs {mb}): re-bench both runs on the same one"
        )
    out = {"dataset": dataset, "scenarios": {}}
    for name, nmax in n_max_scenarios().items():
        r = paired_bootstrap_delta(
            y_a,
            a[f"y_pred__{dataset}"],
            b[f"y_pred__{dataset}"],
            la["t_repeats_s"],
            lb["t_repeats_s"],
            n_boot,
            seed,
            nmax,
            latency_rel_sd=la["log_sd"],
        )
        r["verdict"] = (
            "IMPROVEMENT" if r["ci_low"] > 0 else "WORSE" if r["ci_high"] < 0 else "NOISE"
        )
        out["scenarios"][name] = r
    verdicts = {r["verdict"] for r in out["scenarios"].values()}
    out["verdict"] = verdicts.pop() if len(verdicts) == 1 else "FRAGILE"
    out["calibration"] = {
        k: la[k] for k in ("colab_factor", "colab_calibrated", "harness_calibrated")
    }
    out["machines"] = [ma, mb]
    return out
