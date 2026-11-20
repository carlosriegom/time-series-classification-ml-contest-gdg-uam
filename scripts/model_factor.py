"""Local -> Colab latency factor of THIS machine for the delivered ``model.py`` (``factor_model``).

    uv run python scripts/model_factor.py            # or: make model-factor
    uv run python scripts/model_factor.py --dry-run  # measure and print, write nothing

factor_model = bench of ``model.py`` in Colab / bench of the same ``model.py`` on this machine.
The Colab half is the ``model_bench`` of the newest experiments/colab/colab_eval_<sha>.json (or
``--colab``); the local half is measured here (median of ``rounds x repeats`` bench repeats). The
result goes to this machine's entry of experiments/colab_latency_factor.json, where
tsclf.evaluation.colab_factor prefers it over the reference-suite factor.

Run it on an idle machine and commit the JSON. Repeat it whenever a new Colab measurement of a
changed predict path lands in experiments/colab/. The factor is only as good as the match between
the code measured in Colab and the local code: the script warns if they differ.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from tsclf.metrics.latency import (  # noqa: E402
    bench_predict,
    load_warning,
    machine_id,
    system_load,
)
from tsclf.modelio import load_model  # noqa: E402
from tsclf.paths import DATA, EXPERIMENTS, REPO, add_contest_to_path  # noqa: E402

# what decides the latency of predict: if any of it changed since the Colab run, re-measure there
PREDICT_PATH = ("model.py", "src/tsclf/inference", "src/tsclf/features", "artifacts/current")
DEFAULT_LOG_SD = 0.15  # Colab sessions differ by 15-20 %


def newest_colab_report(folder: Path) -> Path:
    files = sorted(
        folder.glob("colab_eval_*.json"),
        key=lambda p: json.loads(p.read_text(encoding="utf-8"))["date"],
    )
    if not files:
        raise SystemExit(f"no colab_eval_*.json in {folder}: run notebooks/colab_eval.ipynb first")
    return files[-1]


def predict_path_changed(colab_sha: str) -> bool | None:
    """True if the predict path differs between ``colab_sha`` and the working tree.

    None if git does not know that commit.
    """
    r = subprocess.run(
        ["git", "diff", "--quiet", colab_sha, "--", *PREDICT_PATH], cwd=REPO, capture_output=True
    )
    return {0: False, 1: True}.get(r.returncode)


def factor_entry(entry: dict, colab_bench_us: float, local_repeats_us, colab_file: str) -> dict:
    """``entry`` (a machine of colab_latency_factor.json) with ``factor_model`` set."""
    local = float(np.median(local_repeats_us))
    return {
        **entry,
        "factor_model": colab_bench_us / local,
        "factor_model_log_sd": DEFAULT_LOG_SD,
        "factor_model_source": (
            f"Colab bench of model.py {colab_bench_us:.2f} us ({colab_file}) / local bench "
            f"{local:.2f} us (median of {len(local_repeats_us)} repeats)"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--colab", type=Path, help="colab_eval_<sha>.json (default: the newest)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", type=Path, default=EXPERIMENTS / "colab_latency_factor.json")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    colab_path = args.colab or newest_colab_report(EXPERIMENTS / "colab")
    report = json.loads(colab_path.read_text(encoding="utf-8"))
    bench = report["model_bench"]
    colab_us = float(np.median(bench.get("repeat_means_us") or [bench["mean_us"]]))
    changed = predict_path_changed(report["git_sha"])
    if changed is None:
        print(
            f"WARNING: commit {report['git_sha'][:7]} of the Colab run is unknown here (git fetch?)"
        )
    elif changed:
        print(
            f"WARNING: the predict path changed since the Colab run ({report['git_sha'][:7]}): "
            "the factor mixes two versions; re-run notebooks/colab_eval.ipynb on the current code"
        )

    add_contest_to_path()
    from competition_api import Sample, load_dataset

    ds = load_dataset(DATA / "val.npz")
    idx = np.random.default_rng(0).permutation(len(ds))[:2000]
    samples = [Sample(np.array(ds.series[j]), ds.meta_at(int(j))) for j in idx]
    cwd = Path.cwd()
    model = load_model(REPO / "model.py")
    os.chdir(cwd)
    load = system_load()
    if load_warning(load):
        print(f"WARNING: system load {load:.1f}: the bench is probably inflated; re-run when idle")
    repeats = []
    for _ in range(args.rounds):
        repeats += bench_predict(model, samples, 20_000, repeats=args.repeats)["repeat_means_us"]
    spread = float(np.std(repeats) / np.mean(repeats))
    if spread > 0.05:
        print(f"WARNING: bench repeats differ by {spread:.0%} (sd/mean): the machine was not quiet")

    mid = machine_id()
    out = (
        json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {"machines": {}}
    )
    entry = factor_entry(
        out["machines"].get(mid, {}), colab_us, repeats, str(colab_path.relative_to(REPO))
    )
    print(
        f"{mid}: local bench {np.median(repeats):.2f} us, Colab bench {colab_us:.2f} us "
        f"-> factor_model {entry['factor_model']:.3f}"
    )
    if args.dry_run:
        print("dry run: nothing written")
        return 0
    out["machines"][mid] = entry
    out["machines"] = dict(sorted(out["machines"].items()))
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}; commit it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
