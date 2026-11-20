#!/usr/bin/env python
"""Stop hook: if Python files changed, run the fast test suite before Claude finishes.

Blocks the stop (exit 2) when tests fail, at most MAX_BLOCKS consecutive times, so it never loops forever.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")).resolve()
STATE = ROOT / ".claude" / ".state"
MAX_BLOCKS = 2
TIMEOUT_S = 150


def python_files_changed() -> bool:
    out = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT, capture_output=True, text=True
    ).stdout
    for line in out.splitlines():
        path = line[3:].split(" -> ")[-1].strip().strip('"')
        if path.endswith(".py"):
            return True
    return False


def main() -> int:
    data = json.load(sys.stdin)
    STATE.mkdir(parents=True, exist_ok=True)
    counter = STATE / "stop_blocks"
    blocks = int(counter.read_text() or 0) if counter.exists() else 0

    tooling_missing = importlib.util.find_spec("pytest") is None
    if tooling_missing or not (ROOT / "tests").exists() or not python_files_changed():
        counter.write_text("0")
        return 0
    if data.get("stop_hook_active") and blocks >= MAX_BLOCKS:
        counter.write_text("0")
        print(json.dumps({"systemMessage": "Fast tests still failing after 2 attempts; stopping for human review."}))
        return 0

    cmd = [sys.executable, "-m", "pytest", "-m", "fast", "-x", "-q", "--no-header", "-p", "no:cacheprovider"]
    try:
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        counter.write_text(str(blocks + 1))
        print(f"`pytest -m fast` exceeded {TIMEOUT_S}s: move slow tests to the `slow` marker.", file=sys.stderr)
        return 2
    if res.returncode in (0, 5):  # 5 = no tests collected
        counter.write_text("0")
        return 0
    counter.write_text(str(blocks + 1))
    print("Fast tests failed. Fix them before finishing:\n" + (res.stdout + res.stderr)[-4000:], file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
