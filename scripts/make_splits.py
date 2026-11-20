"""Build the fixed train/val splits (seed 0) from data/train_100k.npz.

    uv run python scripts/make_splits.py [--seed 0] [--val-fraction 0.2]

Writes:
    data/splits.npz          train_idx, val_idx (rows of train_100k.npz)
    data/val.npz             val rows, in the format `harness.py --source file:` reads
    data/val_shifted.npz     PROVISIONAL copy of val.npz until the EDA defines the shift model
    data/splits_manifest.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys

import numpy as np

from tsclf.data.splits import save_harness_npz, strata_keys, stratified_split
from tsclf.paths import DATA, add_contest_to_path

add_contest_to_path()
from competition_api import load_dataset  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--level-bins", type=int, default=4)
    args = ap.parse_args(argv)

    ds = load_dataset(DATA / "train_100k.npz")
    keys = strata_keys(ds.labels, ds.meta, args.level_bins)
    train_idx, val_idx = stratified_split(keys, args.val_fraction, args.seed)
    np.savez(DATA / "splits.npz", train_idx=train_idx, val_idx=val_idx)

    meta_val = {k: v[val_idx] for k, v in ds.meta.items()}
    save_harness_npz(
        DATA / "val.npz", ds.series[val_idx], ds.labels[val_idx], meta_val, ds.sample_index[val_idx]
    )
    # Placeholder only: scripts/make_val_shifted.py (run next by `make data`) overwrites it with
    # val transformed by the shift model; evaluate.py refuses to run while it is still a copy.
    shutil.copyfile(DATA / "val.npz", DATA / "val_shifted.npz")

    manifest = {
        "source": "train_100k.npz",
        "seed": args.seed,
        "val_fraction": args.val_fraction,
        "stratify_by": ["label", "group", "sample_rate", f"level_quantile_bin_{args.level_bins}"],
        "n_strata": len(np.unique(keys)),
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "train_class_counts": np.bincount(ds.labels[train_idx], minlength=8).tolist(),
        "val_class_counts": np.bincount(ds.labels[val_idx], minlength=8).tolist(),
        "val_shifted": "PROVISIONAL: identical copy of val.npz; build the real one with "
        "scripts/make_val_shifted.py --config configs/shift_v1.yaml (make data does it)",
    }
    (DATA / "splits_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
