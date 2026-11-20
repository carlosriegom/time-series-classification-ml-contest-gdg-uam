"""(Re)draw the one-page summary figure of registered runs and the leaderboard figure.

    uv run python scripts/plot_run.py                 # every scored run
    uv run python scripts/plot_run.py <id> [<id> ...] # some runs

Writes experiments/figs/<id>.png and experiments/figs/leaderboard.png from the run JSONs
(no model is executed). Runs registered before the latency histogram existed show only the
mean/p50/p99 markers in the latency panel.
"""

from __future__ import annotations

import argparse
import sys

from tsclf.registry import load_runs, write_leaderboard
from tsclf.report.runs import use_agg, write_leaderboard_figure, write_run_figure


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("ids", nargs="*", help="run ids (default: every scored run)")
    args = ap.parse_args(argv)
    use_agg()
    runs = load_runs()
    scored = {r["id"]: r for r in runs if (r.get("metrics") or {}).get("score_hat") is not None}
    missing = [i for i in args.ids if i not in scored]
    if missing:
        sys.exit(f"not a scored run: {', '.join(missing)}")
    failed = []
    for run_id in args.ids or scored:
        try:
            print(f"wrote {write_run_figure(scored[run_id])}")
        except Exception as exc:
            failed.append(run_id)
            print(f"FAILED {run_id}: {type(exc).__name__}: {exc}")
    print(f"wrote {write_leaderboard_figure(runs)}")
    print(f"wrote {write_leaderboard()}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
