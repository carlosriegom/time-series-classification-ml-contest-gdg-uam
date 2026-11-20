#!/usr/bin/env python
"""PreToolUse guard for subagents: allow file writes only under the given path prefixes.

Usage (exec form): python guard_write_paths.py <allowed_prefix> [<allowed_prefix> ...]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main() -> int:
    allowed = sys.argv[1:]
    data = json.load(sys.stdin)
    tool_input = data.get("tool_input") or {}
    raw = tool_input.get("file_path") or tool_input.get("notebook_path")
    if not raw:
        return 0
    root = Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")).resolve()
    target = Path(raw)
    target = (target if target.is_absolute() else root / target).resolve()
    for prefix in allowed:
        base = (root / prefix).resolve()
        if target == base or base in target.parents:
            return 0
    print(f"Blocked: this agent may only write under {allowed}; attempted {target}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
