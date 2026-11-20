"""Build data/val_shifted.npz = data/val.npz perturbed with the v0 shift model (seed 1).

    uv run python scripts/make_val_shifted.py [--seed 1]                       # shift v0 (default)
    uv run python scripts/make_val_shifted.py --config configs/shift_v1.yaml   # shift v1

Replaces the provisional copy written by make_splits.py. Re-run it whenever
src/tsclf/data/shift.py changes (and note that score_hat values before/after are not comparable:
the val_shifted hash changes and scripts/compare.py will refuse to mix them).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from tsclf.data.shift import DEFAULTS, remove_channel_swaps, shift_batch
from tsclf.data.splits import save_harness_npz
from tsclf.paths import DATA, add_contest_to_path

add_contest_to_path()
from competition_api import load_dataset  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--config", type=Path, help="shift v1 config (default: shift v0)")
    args = ap.parse_args(argv)
    val = load_dataset(DATA / "val.npz")
    if args.config is not None:
        return write_v1(val, args.config)
    unswapped, n_swapped = remove_channel_swaps(np.asarray(val.series), np.asarray(val.labels))
    print(f"channel swaps undone: {n_swapped}")
    series = shift_batch(unswapped, args.seed)
    save_harness_npz(DATA / "val_shifted.npz", series, val.labels, val.meta, val.sample_index)
    manifest = json.loads((DATA / "splits_manifest.json").read_text(encoding="utf-8"))
    manifest["val_shifted"] = {
        "shift_model": "tsclf.data.shift v0 (+remove_channel_swaps)",
        "seed": args.seed,
        **DEFAULTS,
    }
    (DATA / "splits_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {DATA / 'val_shifted.npz'} ({len(series)} rows)")
    return 0


def write_v1(val, config: Path) -> int:
    """val_shifted with the shift model v1 (experiment 20261110-shift-v1)."""
    import yaml

    from tsclf.data.shift_v1 import ShiftV1Params, apply_shift_v1

    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    if cfg.get("shift") != "v1":
        raise SystemExit(f"{config}: expected `shift: v1`")
    params = ShiftV1Params.from_dict(cfg["params"])
    meta = {k: np.asarray(v) for k, v in val.meta.items()}
    series, meta = apply_shift_v1(
        np.asarray(val.series), np.asarray(val.labels), meta, params, seed=int(cfg.get("seed", 1))
    )
    save_harness_npz(DATA / "val_shifted.npz", series, val.labels, meta, val.sample_index)
    manifest = json.loads((DATA / "splits_manifest.json").read_text(encoding="utf-8"))
    manifest["val_shifted"] = {
        "shift_model": "tsclf.data.shift_v1",
        "config": str(config),
        "seed": int(cfg.get("seed", 1)),
    }
    (DATA / "splits_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {DATA / 'val_shifted.npz'} ({len(series)} rows, shift v1)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
