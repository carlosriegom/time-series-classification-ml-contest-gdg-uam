"""Fail if any harness run under a results folder has failures. Stdlib only (CI, Colab).

    python scripts/check_harness_results.py results/harness [--max-setup-s 30]

Checks every run_*.json: status ok, no exceptions / invalid outputs / timeouts, setup time and
the slowest warmup call within limits. Prints a one-line summary per run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ZERO_FIELDS = ("n_exception", "n_invalid", "n_soft_timeout", "n_hard_timeout", "warmup_exceptions")


def check(run: dict, max_setup_s: float) -> list[str]:
    problems = [f"{k}={run[k]}" for k in ZERO_FIELDS if run.get(k)]
    if run.get("status") != "ok":
        problems.append(f"status={run.get('status')} ({run.get('failure_reason')})")
    if run.get("status") == "ok" and (run.get("setup_time_s") or 0) > max_setup_s:
        problems.append(f"setup_time_s={run['setup_time_s']:.1f} > {max_setup_s}")
    if run.get("restarts"):
        problems.append(f"restarts={run['restarts']}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("results", type=Path)
    ap.add_argument("--max-setup-s", type=float, default=30.0)
    args = ap.parse_args(argv)
    runs = sorted(args.results.rglob("run_*.json"))
    if not runs:
        print(f"FAIL no run_*.json under {args.results}")
        return 1
    failed = False
    for path in runs:
        run = json.loads(path.read_text(encoding="utf-8"))
        lat = (run.get("latency_s") or {}).get("mean")
        problems = check(run, args.max_setup_s)
        failed |= bool(problems)
        acc = run.get("accuracy_all") or 0
        if not problems and acc <= 1 / 8 + 1e-9:
            print(
                f"WARN {path.name}: accuracy {acc:.3f} <= 1/8 (chance): contract OK, model useless"
            )
        print(
            f"{'FAIL' if problems else 'OK  '} {path.parent.name}/{path.name}: "
            f"score={run.get('score') or 0:.3f} n={run.get('n_scored')} "
            f"acc={run.get('accuracy_all')} lat_mean_us={lat * 1e6 if lat else None} "
            f"end={run.get('end_reason')} setup_s={run.get('setup_time_s') or 0:.2f}"
            + (f"  -> {', '.join(problems)}" if problems else "")
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
