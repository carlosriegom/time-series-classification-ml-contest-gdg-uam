#!/usr/bin/env python
"""PostToolUse hook: format and lint the file Claude just edited.

Exit 2 sends remaining lint errors back to Claude (the edit already happened; this asks for a fix).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys


def main() -> int:
    data = json.load(sys.stdin)
    tool_input = data.get("tool_input") or {}
    path = tool_input.get("file_path") or tool_input.get("notebook_path")
    if not path or not path.endswith((".py", ".ipynb")):
        return 0
    ruff = shutil.which("ruff")
    if ruff is None:  # tooling not installed yet: never block on missing tools
        return 0
    subprocess.run([ruff, "format", "--quiet", path], check=False)
    res = subprocess.run(
        [ruff, "check", "--fix", "--quiet", "--output-format", "concise", path],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        print(f"ruff found issues in {path} (fix them):\n{res.stdout[-3000:]}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
