"""Execute a notebook top to bottom and save it with its outputs (in place by default).

    uv run python scripts/run_notebook.py notebooks/01_eda_data_and_shift.ipynb [--out other.ipynb]

The kernel runs with the notebook's folder as working directory and the project's Python
(``python3`` kernel of this environment), exactly like opening it in Jupyter or VS Code.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("notebook", type=Path)
    ap.add_argument("--out", type=Path, help="default: overwrite the input")
    ap.add_argument("--timeout", type=int, default=1800, help="per-cell timeout (s)")
    args = ap.parse_args(argv)
    nb = nbformat.read(args.notebook, as_version=4)
    t0 = time.perf_counter()
    client = NotebookClient(
        nb,
        timeout=args.timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(args.notebook.parent.resolve())}},
    )
    client.execute()
    out = args.out or args.notebook
    nbformat.write(nb, out)
    size = out.stat().st_size / 1e6
    print(f"executed {args.notebook} in {time.perf_counter() - t0:.0f} s -> {out} ({size:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
