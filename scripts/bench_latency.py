"""Benchmark ``predict`` latency and/or the reference suite; prints JSON.

    uv run python scripts/bench_latency.py --model model.py [--data data/val.npz] [--n 20000]
    uv run python scripts/bench_latency.py --suite   # -> latency_reference/local_<machine>.json

Like the harness, numerical libraries are limited to one thread. The samples are built
before timing; each call is timed individually with perf_counter_ns.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from tsclf.metrics.latency import (  # noqa: E402
    bench_predict,
    environment_info,
    git_sha,
    local_suite_path,
    reference_suite,
)
from tsclf.modelio import load_model  # noqa: E402
from tsclf.paths import DATA, REPO, add_contest_to_path  # noqa: E402

add_contest_to_path()
from competition_api import Sample, load_dataset  # noqa: E402


def load_samples(path: Path | None, n: int = 2000) -> tuple[list, str]:
    if path is not None and path.exists():
        ds = load_dataset(path)
        idx = np.random.default_rng(0).permutation(len(ds))[:n]
        # copies: no views into the memory-mapped file
        samples = [Sample(np.array(ds.series[j]), ds.meta_at(int(j))) for j in idx]
        return samples, str(path.relative_to(REPO))
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        x = rng.normal(size=(4, 256)).astype(np.float32)
        if i % 7 == 0:
            x[i % 4, 20:60] = np.nan
        meta = {
            "sample_rate": float(1 + i % 2),
            "group": "ABC"[i % 3],
            "level": float(rng.normal()),
        }
        out.append(Sample(x, meta))
    return out, "synthetic"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", type=Path, help="participant model file to benchmark")
    ap.add_argument(
        "--data", type=Path, default=DATA / "val.npz", help="samples (synthetic if absent)"
    )
    ap.add_argument("--n", type=int, default=20_000, help="timed calls per repeat (>= 20000)")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--suite", action="store_true", help="run the reference suite")
    ap.add_argument("--repeats", type=int, default=5, help="repetitions (median of means)")
    ap.add_argument("--out", type=Path, help="also write the JSON here")
    ap.add_argument("--label", default="local", help="free label, e.g. local or colab")
    args = ap.parse_args(argv)
    if not args.model and not args.suite:
        ap.error("pass --model and/or --suite")
    if args.suite and args.out is None and args.label == "local":
        args.out = local_suite_path()  # one reference file per machine (no overwrites)

    report = {
        "label": args.label,
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "git_sha": git_sha(str(REPO)),
        "environment": environment_info(),
    }
    if args.suite:
        report["suite"] = reference_suite(args.n, args.repeats, args.warmup)
    if args.model:
        cwd = Path.cwd()
        samples, source = load_samples(args.data if args.data.is_absolute() else cwd / args.data)
        t0 = time.perf_counter()
        model = load_model(args.model.resolve())
        setup_s = time.perf_counter() - t0
        os.chdir(cwd)
        report["model"] = {
            "path": str(args.model),
            "data": source,
            "setup_s": setup_s,
            **bench_predict(model, samples, args.n, args.warmup, args.repeats),
        }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
