"""Register a run in experiments/runs/<id>.json and regenerate experiments/leaderboard.md.

    uv run python scripts/register_run.py --id 20261101-foo --metrics results/eval/foo.json \
        [--config configs/foo.yaml] [--kind model|measurement] [--decision pending] [--notes "..."]

``--metrics`` is a JSON file whose object becomes ``metrics`` (if it has a top-level
``metrics`` key, that is used instead). ``--set key=value`` adds or overrides metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tsclf.registry import register_run


def load_config(path: Path | None) -> dict:
    if path is None:
        return {}
    text = path.read_text(encoding="utf-8")
    if path.suffix in (".yaml", ".yml"):
        import yaml

        return yaml.safe_load(text) or {}
    return json.loads(text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--id", required=True)
    ap.add_argument("--metrics", type=Path)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="JSON value")
    ap.add_argument("--config", type=Path)
    ap.add_argument("--kind", default="model")
    ap.add_argument("--hypothesis", default="")
    ap.add_argument("--decision", default="pending")
    ap.add_argument("--notes", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--allow-dirty", action="store_true", help="register despite uncommitted changes"
    )
    args = ap.parse_args(argv)

    metrics: dict = {}
    if args.metrics:
        data = json.loads(args.metrics.read_text(encoding="utf-8"))
        metrics = data.get("metrics", data)
    for item in args.set:
        key, _, value = item.partition("=")
        try:
            metrics[key] = json.loads(value)
        except json.JSONDecodeError:
            metrics[key] = value
    path = register_run(
        args.id,
        metrics,
        load_config(args.config),
        args.kind,
        args.hypothesis,
        args.decision,
        args.notes,
        args.force,
        args.allow_dirty,
    )
    print(f"registered {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
