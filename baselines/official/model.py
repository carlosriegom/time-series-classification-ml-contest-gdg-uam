"""Official baseline (contest/examples) trained on our train split, wrapped for harness/evaluate.

Reference only, NOT a submission: it uses scikit-learn at inference time.
Train it with ``uv run python scripts/train_baseline.py``.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONTEST = HERE.parents[1] / "contest"
for p in (CONTEST, CONTEST / "examples"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from baseline_model import features  # noqa: E402  (official feature code, unchanged)

MODEL_FILE = HERE / "baseline_model.pkl"


class Model:
    def __init__(self) -> None:
        with open(MODEL_FILE, "rb") as fh:
            self.classifier = pickle.load(fh)

    def predict(self, x) -> int:
        return int(self.classifier.predict(features(x)[np.newaxis, :])[0])
