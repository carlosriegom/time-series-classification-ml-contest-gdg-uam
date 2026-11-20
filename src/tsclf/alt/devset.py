"""The ``dev`` selection set (model selection without touching ``val_shifted``) and a report on it.

``dev`` = calib rows of ``tsclf.data.splits.calib_split`` (seed 0) perturbed with
``apply_shift_v1`` (``configs/shift_v1.yaml``) at seeds 101-105: 5 copies of ~8 000 rows.
Variants are compared here; ``val_shifted`` is only looked at to confirm a candidate.

The report fits the decision biases with a 2-fold cross-fit over ORIGINAL rows (the 5 copies of
a row go to the same fold), so the biases never see the rows they are scored on.

Rules:
  * Train candidate models on the FIT rows of ``calib_split`` only; calib rows are dev.
  * The v1 model fitted its decision biases on exactly these rows and seeds
    (configs/model_v1.yaml), so its ``argmax_*`` numbers here are optimistic. Compare models
    with the cross-fit numbers (``a_k``, ``Q``, ``score_hat``), which refit the biases out of
    sample for every model alike.
"""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import yaml

from tsclf.data.shift_v1 import ShiftV1Params, apply_shift_v1
from tsclf.data.splits import calib_split
from tsclf.decision.policy import fit_coordinate_ascent
from tsclf.metrics.pairs import auc
from tsclf.metrics.score import class_rates, confusion_from_predictions, quality, score_hat
from tsclf.paths import DATA, REPO, add_contest_to_path

DEV_SEEDS = (101, 102, 103, 104, 105)
SHIFT_CONFIG = REPO / "configs" / "shift_v1.yaml"
CACHE = DATA / "cache"
PAIRS = {"6v7": (6, 7), "0v3": (0, 3)}


def _definition() -> dict:
    return {
        "split_seed": 0,
        "seeds": list(DEV_SEEDS),
        "shift": yaml.safe_load(SHIFT_CONFIG.read_text(encoding="utf-8"))["params"],
    }


def dev_hash() -> str:
    """Hash of the dev definition (shift parameters + seeds): part of every dev result."""
    blob = json.dumps(_definition(), sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:8]


def build_dev(use_cache: bool = True) -> dict:
    """{series (n, 4, 256) float32, labels, row_id, meta{sample_rate, group, level}}."""
    path = CACHE / f"dev_shift_v1_{dev_hash()}.npz"
    if use_cache and path.exists():
        d = np.load(path)
        meta = {k.removeprefix("meta__"): d[k] for k in d.files if k.startswith("meta__")}
        return {"series": d["series"], "labels": d["labels"], "row_id": d["row_id"], "meta": meta}
    add_contest_to_path()
    from competition_api import load_dataset

    ds = load_dataset(DATA / "train_100k.npz")
    _, cal_idx = calib_split(np.load(DATA / "splits.npz")["train_idx"], 0)
    params = ShiftV1Params.from_dict(_definition()["shift"])
    S = np.asarray(ds.series[cal_idx])
    y = np.asarray(ds.labels).astype(np.int64)[cal_idx]
    m = {k: np.asarray(v)[cal_idx] for k, v in ds.meta.items()}
    parts = [apply_shift_v1(S, y, m, params, seed=s) for s in DEV_SEEDS]
    out = {
        "series": np.concatenate([p[0] for p in parts]).astype(np.float32),
        "labels": np.tile(y, len(DEV_SEEDS)),
        "row_id": np.tile(cal_idx, len(DEV_SEEDS)),
        "meta": {k: np.concatenate([p[1][k] for p in parts]) for k in parts[0][1]},
    }
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        series=out["series"],
        labels=out["labels"],
        row_id=out["row_id"],
        **{f"meta__{k}": v for k, v in out["meta"].items()},
    )
    return out


def samples(dev: dict):
    """Harness-like samples (read-only float32 series, scalar meta dict) of ``dev``."""
    keys = list(dev["meta"])
    for j in range(len(dev["labels"])):
        x = np.ascontiguousarray(dev["series"][j])
        x.setflags(write=False)
        meta = {k: dev["meta"][k][j].item() for k in keys}
        yield SimpleNamespace(series=x, meta=meta)


def model_logits(model, dev: dict) -> np.ndarray:
    """(n, 8) float64 from the model's ``logits(x)`` (NaN row if a call fails)."""
    out = np.full((len(dev["labels"]), 8), np.nan)
    for j, s in enumerate(samples(dev)):
        try:
            out[j] = np.asarray(model.logits(s), dtype=np.float64).reshape(8)
        except Exception:
            pass
    return out


def folds(row_id: np.ndarray, seed: int = 0) -> np.ndarray:
    """0/1 fold per row; all copies of an original row share the fold."""
    rows = np.unique(row_id)
    perm = np.random.default_rng(seed).permutation(len(rows))
    fold_of = dict(zip(rows, perm % 2, strict=True))
    return np.array([fold_of[r] for r in row_id], dtype=np.int64)


def dev_report(logits: np.ndarray, labels: np.ndarray, row_id: np.ndarray, t_bar_us: float) -> dict:
    """a_k / Q / score_hat at ``t_bar_us`` with cross-fitted biases, argmax a_k, pair AUCs."""
    z = np.where(np.isfinite(logits), logits, -1e9)
    y = np.asarray(labels, dtype=np.int64)
    f = folds(row_id)
    pred = np.empty(len(y), dtype=np.int64)
    for k in (0, 1):
        pol = fit_coordinate_ascent(z[f != k], y[f != k], t_bar=t_bar_us * 1e-6)
        pred[f == k] = pol.predict(z[f == k])
    a, e = class_rates(confusion_from_predictions(y, pred))
    a0, e0 = class_rates(confusion_from_predictions(y, z.argmax(1)))
    pairs = {}
    for name, (p, q) in PAIRS.items():
        sel = (y == p) | (y == q)
        pairs[name] = auc(z[sel, p] - z[sel, q], y[sel] == p)
    return {
        "dev_hash": dev_hash(),
        "n": len(y),
        "t_bar_us": t_bar_us,
        "a_k": a.round(4).tolist(),
        "Q": quality(a, e),
        "score_hat": score_hat(a, e, t_bar_us * 1e-6),
        "min_a_k": float(a.min()),
        "argmax_a_k": a0.round(4).tolist(),
        "argmax_Q": quality(a0, e0),
        "auc": pairs,
        "n_nan_rows": int((~np.isfinite(logits)).any(1).sum()),
    }
