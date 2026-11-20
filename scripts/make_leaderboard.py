"""Regenerate experiments/leaderboard.md and experiments/figs/leaderboard.png from the runs."""

from __future__ import annotations

import sys

from tsclf.registry import write_leaderboard
from tsclf.report.runs import use_agg, write_leaderboard_figure

if __name__ == "__main__":
    use_agg()
    print(f"wrote {write_leaderboard_figure()}")
    print(f"wrote {write_leaderboard()}")
    sys.exit(0)
