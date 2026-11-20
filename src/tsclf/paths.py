"""Repository paths. Training/tooling only: inference code builds paths from ``model.py``."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONTEST = REPO / "contest"
DATA = REPO / "data"
RESULTS = REPO / "results"
EXPERIMENTS = REPO / "experiments"


def add_contest_to_path() -> Path:
    """Make ``competition_api`` and ``harness`` importable from the contest submodule."""
    if not (CONTEST / "competition_api.py").exists():
        raise FileNotFoundError(f"{CONTEST} is empty: run `git submodule update --init`")
    if str(CONTEST) not in sys.path:
        sys.path.insert(0, str(CONTEST))
    return CONTEST
