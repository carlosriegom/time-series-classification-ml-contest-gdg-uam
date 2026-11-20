"""Train the official baseline (contest/examples) on our fixed train split.

    uv run python scripts/train_baseline.py [--seed 0]

Feature code and classifier settings are imported unchanged from contest/examples; only the
training rows differ (data/splits.npz train_idx instead of a random 80 %). Writes
baselines/official/baseline_model.pkl (gitignored).
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time

import numpy as np

from tsclf.paths import CONTEST, DATA, REPO, add_contest_to_path

add_contest_to_path()
sys.path.insert(0, str(CONTEST / "examples"))
from baseline_model import features  # noqa: E402
from baseline_train import make_classifier  # noqa: E402
from competition_api import load_dataset  # noqa: E402

OUT = REPO / "baselines" / "official" / "baseline_model.pkl"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    ds = load_dataset(DATA / "train_100k.npz")
    train_idx = np.load(DATA / "splits.npz")["train_idx"]
    t0 = time.perf_counter()
    X = np.stack([features(ds[int(j)]) for j in train_idx])
    y = np.asarray(ds.labels)[train_idx]
    print(f"features: {X.shape} in {time.perf_counter() - t0:.0f} s")
    t0 = time.perf_counter()
    clf = make_classifier(args.seed).fit(X, y)
    print(
        f"fit: {time.perf_counter() - t0:.0f} s, train accuracy {np.mean(clf.predict(X) == y):.3f}"
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "wb") as fh:
        pickle.dump(clf, fh)
    print(f"saved {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
