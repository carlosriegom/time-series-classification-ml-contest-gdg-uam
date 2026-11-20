"""Fixed, stratified train/val splits and export in the format the official harness reads."""

from __future__ import annotations

from pathlib import Path

import numpy as np

META_PREFIX = "meta__"  # same prefix as competition_api.META_PREFIX


def strata_keys(
    labels: np.ndarray, meta: dict[str, np.ndarray], n_level_bins: int = 4
) -> np.ndarray:
    """Integer stratum id per row: class x group x sample_rate x quantile bin of ``level``.

    Meta fields that are missing are simply left out of the key.
    """
    parts = [np.asarray(labels)]
    for name in ("group", "sample_rate"):
        if name in meta:
            parts.append(np.unique(np.asarray(meta[name]), return_inverse=True)[1])
    if "level" in meta and n_level_bins > 1:
        level = np.asarray(meta["level"], dtype=np.float64)
        edges = np.nanquantile(level, np.linspace(0, 1, n_level_bins + 1)[1:-1])
        parts.append(np.searchsorted(edges, level, side="right"))
    key = np.zeros(len(labels), dtype=np.int64)
    for p in parts:
        p = np.asarray(p, dtype=np.int64)
        key = key * (int(p.max()) + 1) + p
    return key


def stratified_split(
    keys: np.ndarray, val_fraction: float = 0.2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Split row indices so every stratum keeps ``val_fraction`` of its rows in val.

    Returns sorted ``(train_idx, val_idx)``. Deterministic given ``keys`` and ``seed``.
    """
    rng = np.random.default_rng(seed)
    order = np.argsort(keys, kind="stable")
    bounds = np.flatnonzero(np.diff(keys[order])) + 1
    val = []
    for group in np.split(order, bounds):
        n_val = round(val_fraction * len(group))
        val.append(rng.permutation(group)[:n_val])
    val_idx = np.sort(np.concatenate(val))
    train_mask = np.ones(len(keys), dtype=bool)
    train_mask[val_idx] = False
    return np.flatnonzero(train_mask), val_idx


def calib_split(train_idx: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(fit_idx, calib_idx): 90 / 10 % of the train split, both sorted.

    The calib rows never reach the network fit; they are used to fit the decision biases
    (every training script and the decision-bias refit must agree on them).
    """
    perm = np.random.default_rng(seed).permutation(np.asarray(train_idx))
    n_cal = len(perm) // 10
    return np.sort(perm[n_cal:]), np.sort(perm[:n_cal])


def save_harness_npz(
    path: Path,
    series: np.ndarray,
    labels: np.ndarray,
    meta: dict[str, np.ndarray],
    sample_index: np.ndarray,
) -> None:
    """Write an uncompressed ``.npz`` that ``competition_api.load_dataset`` can mmap."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        series=np.ascontiguousarray(series, dtype=np.float32),
        labels=np.asarray(labels, dtype=np.int64),
        sample_index=np.asarray(sample_index, dtype=np.int64),
        **{f"{META_PREFIX}{k}": np.asarray(v) for k, v in meta.items()},
    )
