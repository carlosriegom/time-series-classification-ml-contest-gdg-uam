"""Calibrate harness predict latency against the bench: ratio t_harness / t_bench vs t_bench.

    uv run python scripts/calibrate_harness_factor.py [--reps 1 20 200] [--runs 2]

For each probe size (baselines/probes/numba_work with PROBE_REPS=r) it runs scripts/bench_latency.py
(5 repeats) and the official harness on data/train_100k.npz and stores the ratio per probe.
tsclf.evaluation.harness_latency interpolates the ratio in log(t_bench) and holds it constant
outside the measured range (flagged as extrapolated). Locally the extra harness cost behaves
like a saturating additive term (~0.5 us at 1.5 us, ~6-8 us from 30 us on), so neither a single
factor nor an affine fit describes it. Writes experiments/harness_latency_factor.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from tsclf.paths import DATA, EXPERIMENTS, REPO

PROBE = REPO / "baselines" / "probes" / "numba_work" / "model.py"


def run(cmd: list[str], env: dict) -> None:
    subprocess.run(cmd, cwd=REPO, env=env, check=True, capture_output=True, text=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--reps", type=int, nargs="+", default=[1, 20, 200])
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--budget", type=float, default=20.0)
    ap.add_argument("--out", type=Path, default=EXPERIMENTS / "harness_latency_factor.json")
    args = ap.parse_args(argv)

    points = []
    with tempfile.TemporaryDirectory() as tmp:
        for reps in args.reps:
            env = {**os.environ, "PROBE_REPS": str(reps)}
            bench_json = Path(tmp) / f"bench_{reps}.json"
            run(
                [
                    sys.executable,
                    "scripts/bench_latency.py",
                    "--model",
                    str(PROBE),
                    "--data",
                    str(DATA / "train_100k.npz"),
                    "--out",
                    str(bench_json),
                ],
                env,
            )
            bench = json.loads(bench_json.read_text(encoding="utf-8"))["model"]
            out = Path(tmp) / f"harness_{reps}"
            run(
                [
                    sys.executable,
                    "contest/harness.py",
                    "evaluate",
                    "--model",
                    str(PROBE),
                    "--source",
                    f"file:{DATA / 'train_100k.npz'}",
                    "--runs",
                    str(args.runs),
                    "--set",
                    f"time_budget_s={args.budget}",
                    "--out",
                    str(out),
                ],
                env,
            )
            hm = [
                json.loads(p.read_text(encoding="utf-8"))["latency_s"]["mean"] * 1e6
                for p in sorted(out.rglob("run_*.json"))
            ]
            points.append(
                {
                    "probe_reps": reps,
                    "bench_mean_us": bench["mean_us"],
                    "bench_repeat_means_us": bench["repeat_means_us"],
                    "harness_mean_us": hm,
                    "ratio": float(np.mean(hm) / bench["mean_us"]),
                }
            )
            print(
                f"reps {reps:>4}: bench {bench['mean_us']:9.3f} us  harness "
                f"{np.mean(hm):9.3f} us  ratio {points[-1]['ratio']:.3f}"
            )

    tb = np.array([p["bench_mean_us"] for p in points])
    order = np.argsort(tb)
    result = {
        "model": "ratio(t_bench) interpolated in log(t_bench); constant outside the range",
        "bench_us": tb[order].tolist(),
        "ratio": np.array([p["ratio"] for p in points])[order].tolist(),
        "valid_bench_range_us": [float(tb.min()), float(tb.max())],
        "points": points,
        "probe": str(PROBE.relative_to(REPO)),
        "source": "file:data/train_100k.npz",
        "measured_on": "local; repeat in Colab",
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
