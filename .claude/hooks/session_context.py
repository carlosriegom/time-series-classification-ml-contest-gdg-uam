#!/usr/bin/env python
"""SessionStart hook: print live project state; stdout is added to Claude's context."""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")).resolve()


def sh(*args: str) -> str:
    try:
        return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def leaderboard(top: int = 5) -> list[str]:
    runs = []
    for f in (ROOT / "experiments" / "runs").glob("*.json"):
        try:
            r = json.loads(f.read_text())
            runs.append(r)
        except Exception:
            continue
    runs.sort(key=lambda r: r.get("metrics", {}).get("score_hat", float("-inf")), reverse=True)
    rows = []
    for r in runs[:top]:
        m = r.get("metrics", {})
        rows.append(
            f"  {r.get('id', '?')}: score_hat={m.get('score_hat', '?')} "
            f"lat_colab_us={m.get('latency_colab_us', '?')} min_class_acc={m.get('min_class_acc', '?')} "
            f"[{r.get('decision', 'pending')}]"
        )
    return rows


def main() -> None:
    lines = [
        f"[live project context {dt.datetime.now():%Y-%m-%d %H:%M}]",
        f"Current branch: {sh('git', 'branch', '--show-current') or '?'}",
    ]
    status = sh("git", "status", "--short")
    lines.append(f"Uncommitted changes: {len(status.splitlines()) if status else 0}")
    log = sh("git", "log", "--oneline", "-5")
    if log:
        lines.append("Recent commits:\n" + "\n".join("  " + x for x in log.splitlines()))
    lb = leaderboard()
    lines.append("Top runs (score_hat):\n" + ("\n".join(lb) if lb else "  (no registered runs)"))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
