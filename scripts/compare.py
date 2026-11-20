"""Paired bootstrap comparison of two registered runs (the §6 "improvement" test).

    uv run python scripts/compare.py <run_A> <run_B> [--dataset val_shifted] [--n-boot 5000]

Uses experiments/preds/<id>.npz (written by `scripts/evaluate.py --register`). Both runs must
have been evaluated on the same val_shifted/splits (checked by hash); their raw bench latencies
are rescaled with the current harness and Colab calibrations. B improves on A only if the CI95
of Δscore_hat = B - A excludes 0 in every N_max scenario. Also draws
results/compare/<A>__vs__<B>.png (per-class recall change with paired bootstrap CI).
"""

from __future__ import annotations

import argparse
import json
import sys

from tsclf.evaluation import IncomparableRuns, compare_runs
from tsclf.paths import EXPERIMENTS


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--dataset", default="val_shifted")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--no-figure", action="store_true", help="skip results/compare/<a>__vs__<b>.png"
    )
    args = ap.parse_args(argv)
    paths = [EXPERIMENTS / "preds" / f"{r}.npz" for r in (args.run_a, args.run_b)]
    for p in paths:
        if not p.exists():
            sys.exit(f"{p} missing: register the run with scripts/evaluate.py --register")
    try:
        r = compare_runs(*paths, args.dataset, args.n_boot, args.seed)
    except IncomparableRuns as e:
        sys.exit(f"INCOMPARABLE: {e}")
    print(json.dumps(r, indent=2))
    for name, s in r["scenarios"].items():
        print(
            f"[{name}] {args.run_b} vs {args.run_a}: Δscore_hat {s['delta']:+.2f} "
            f"[{s['ci_low']:+.2f}, {s['ci_high']:+.2f}] -> {s['verdict']}"
        )
    print(f"verdict: {r['verdict']}")
    if not args.no_figure:
        print(f"wrote {write_figure(args, paths, r)}")
    return 0


def write_figure(args, paths, result: dict):
    """Per-class recall change (paired bootstrap) and Δscore_hat per scenario."""
    import numpy as np

    from tsclf.report.runs import compare_figure_path, use_agg

    use_agg()
    from tsclf.report import figures

    a, b = (np.load(p) for p in paths)
    fig = figures.comparison(
        args.run_a,
        args.run_b,
        a[f"y_true__{args.dataset}"],
        a[f"y_pred__{args.dataset}"],
        b[f"y_pred__{args.dataset}"],
        result,
    )
    return figures.save(fig, compare_figure_path(args.run_a, args.run_b))


if __name__ == "__main__":
    sys.exit(main())
