"""Load the contest splits as in-memory arrays for analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tsclf.paths import DATA, add_contest_to_path

FILES = {
    "train": "train_100k.npz",
    "val": "val.npz",
    "val_shifted": "val_shifted.npz",
    "test_demo": "test_demo.npz",
}
N_CLASSES = 8


@dataclass
class Split:
    """One dataset held in memory.

    Attributes
    ----------
    name : str
        Split name (a key of ``FILES``).
    series : np.ndarray
        ``(n, 4, 256)`` float32, may contain NaN.
    labels : np.ndarray
        ``(n,)`` int64 class ids.
    meta : dict[str, np.ndarray]
        ``sample_rate`` (float), ``group`` (str) and ``level`` (float) per sample.
    rows : np.ndarray
        Row indices in the source file (useful to trace a sample back).
    """

    name: str
    series: np.ndarray
    labels: np.ndarray
    meta: dict
    rows: np.ndarray

    def __len__(self) -> int:
        return len(self.labels)

    def subset(self, mask_or_idx) -> Split:
        idx = np.flatnonzero(mask_or_idx) if np.asarray(mask_or_idx).dtype == bool else mask_or_idx
        meta = {k: v[idx] for k, v in self.meta.items()}
        return Split(self.name, self.series[idx], self.labels[idx], meta, self.rows[idx])


def load_split(name: str, n_per_class: int | None = None, seed: int = 0) -> Split:
    """Load ``name`` into memory, optionally as a class-stratified random subsample.

    Parameters
    ----------
    name : str
        One of ``train``, ``val``, ``val_shifted``, ``test_demo``.
    n_per_class : int, optional
        Rows drawn without replacement from each class (all rows if None or if a class is
        smaller). Stratifying gives every class the same weight, like the uniform test prior.
    seed : int
        Seed of the subsample.
    """
    add_contest_to_path()
    from competition_api import load_dataset

    ds = load_dataset(DATA / FILES[name])
    labels = np.asarray(ds.labels, dtype=np.int64)
    if n_per_class is None:
        rows = np.arange(len(labels))
    else:
        rng = np.random.default_rng(seed)
        rows = np.sort(
            np.concatenate(
                [
                    rng.choice(idx, min(n_per_class, len(idx)), replace=False)
                    for idx in (np.flatnonzero(labels == k) for k in range(N_CLASSES))
                ]
            )
        )
    meta = {k: np.asarray(v)[rows] for k, v in ds.meta.items()}
    meta["group"] = meta["group"].astype(str)
    series = np.asarray(ds.series[rows], dtype=np.float32)
    return Split(name, series, labels[rows], meta, rows)
