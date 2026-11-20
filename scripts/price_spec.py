"""Local latency price of a v2 feature specification (generated kernel, end to end).

    uv run python scripts/price_spec.py --spec configs/features_v2_v7e.json --hidden 64
    uv run python scripts/price_spec.py --spec artifacts/current/config.json   # its "features"
    uv run python scripts/price_spec.py --v1 --hidden 64                       # v1 reference

Builds the kernel of ``tsclf.features.v2.make_predictor_v2`` for the specification with random
weights of the right shape (latency does not depend on their values), and times it on real
``val_shifted`` samples: compute only (inside a numba loop) and one call from Python (with
dispatch, as ``model.py`` calls it). Also times the v1 specification with the same hidden size,
so the difference is the price of the change. LOCAL numbers: Colab is about x2 for compute and
the A/B in ``notebooks/colab_eval.ipynb`` decides.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from tsclf.features.v2 import spec_hash, v1_spec  # noqa: E402
from tsclf.features.v2_price import kernel_price  # noqa: E402
from tsclf.paths import DATA, add_contest_to_path  # noqa: E402

add_contest_to_path()
from competition_api import load_dataset  # noqa: E402


def load_spec(path: Path) -> list:
    d = json.loads(path.read_text())
    return d["features"] if isinstance(d, dict) else d


def price(spec, hidden: int, X: np.ndarray, sr: np.ndarray, reps: int) -> dict:
    return kernel_price(spec, hidden, X, sr, reps)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--spec", type=Path, help="JSON list, or a config.json with 'features'")
    ap.add_argument("--v1", action="store_true", help="price the v1 specification only")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args(argv)
    if not args.spec and not args.v1:
        ap.error("pass --spec or --v1")

    ds = load_dataset(DATA / "val_shifted.npz")
    idx = np.random.default_rng(0).permutation(len(ds))[: args.n]
    X = np.ascontiguousarray(np.stack([np.asarray(ds.series[j]) for j in idx]))
    X.setflags(write=False)
    sr = np.asarray(ds.meta["sample_rate"], dtype=np.float64)[idx]

    ref = price(v1_spec(), args.hidden, X, sr, args.reps)
    print(
        f"v1 spec           F={ref['n_features']:3d} H={args.hidden:3d}  compute "
        f"{ref['compute_us']:6.3f} us   python call {ref['python_call_us']:6.3f} us"
    )
    if args.spec:
        spec = load_spec(args.spec)
        p = price(spec, args.hidden, X, sr, args.reps)
        d = p["compute_us"] - ref["compute_us"]
        print(
            f"{args.spec.name[:16]:<17} F={p['n_features']:3d} H={args.hidden:3d}  compute "
            f"{p['compute_us']:6.3f} us   python call {p['python_call_us']:6.3f} us"
        )
        print(
            f"difference vs v1: {d:+.3f} us local compute  ~ {2 * d:+.2f} us Colab  "
            f"~ {-1.8 * 2 * d:+.1f} % of Score at 27.8 us (A/B in Colab decides)"
        )
        print(
            f"spec hash {spec_hash(spec)[:12]}   compile {p['compile_s']:.1f} s (setup limit 120 s)"
        )
        if p["compile_s"] > 20:
            print("WARNING: slow compilation; Colab is slower than this machine")
    return 0


if __name__ == "__main__":
    sys.exit(main())
