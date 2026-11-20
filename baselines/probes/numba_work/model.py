"""Latency probe with tunable work: PROBE_REPS passes of a numba kernel over the series.

Used by scripts/calibrate_harness_factor.py to relate in-process bench latency to harness latency
(PROBE_REPS=1 is ~1.5 us locally; latency grows roughly linearly with it).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from tsclf.inference.runtime import NJIT_OPTS, njit, warmup  # noqa: E402

REPS = int(os.environ.get("PROBE_REPS", "1"))


@njit(**NJIT_OPTS)
def _work(series, reps):
    acc = 0.0
    for r in range(reps):
        for c in range(series.shape[0]):
            for t in range(series.shape[1]):
                v = series[c, t]
                if np.isfinite(v):
                    acc += v * (r + 1)
    return acc


class Model:
    def __init__(self) -> None:
        warmup()
        _work(np.zeros((4, 256), dtype=np.float32), REPS)

    def predict(self, x) -> int:
        try:
            return 1 if _work(x.series, REPS) > 0.0 else 0
        except Exception:
            return 0
