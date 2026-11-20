"""Bring a notebooks/colab_eval.ipynb result into the repo (from W&B or a downloaded JSON).

    uv run python scripts/pull_colab_results.py --file ~/Downloads/colab_eval_abc1234.json
    uv run python scripts/pull_colab_results.py --wandb [--entity ENTITY] [--project NAME]

Writes experiments/colab/colab_eval_<sha>.json and the suite part to
experiments/latency_reference/colab.json, then prints the command for colab_factor.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from tsclf.paths import EXPERIMENTS


def from_wandb(entity: str | None, project: str) -> dict:
    import wandb

    api = wandb.Api()
    path = f"{entity}/{project}" if entity else project
    runs = api.runs(path, filters={"jobType": "colab-eval"}, order="-created_at")
    if not runs:
        raise SystemExit(f"no colab-eval runs in W&B project {path}")
    run = runs[0]
    art = next(a for a in run.logged_artifacts() if a.type == "colab-eval")
    with tempfile.TemporaryDirectory() as tmp:
        art.download(root=tmp)
        return json.loads((Path(tmp) / "colab_eval.json").read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", type=Path)
    src.add_argument("--wandb", action="store_true")
    ap.add_argument("--entity")
    ap.add_argument("--project", default="gdg-uam-mlcontest")
    args = ap.parse_args(argv)

    report = (
        json.loads(args.file.read_text(encoding="utf-8"))
        if args.file
        else from_wandb(args.entity, args.project)
    )
    sha = report["git_sha"][:7]
    out = EXPERIMENTS / "colab" / f"colab_eval_{sha}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    suite = EXPERIMENTS / "latency_reference" / "colab.json"
    suite.parent.mkdir(parents=True, exist_ok=True)
    suite.write_text(json.dumps(report["suite"], indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}\nwrote {suite}")
    ratio = colab_harness_ratio(report, out)
    if ratio is not None:
        path = EXPERIMENTS / "harness_latency_factor_colab.json"
        path.write_text(json.dumps(ratio, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path} (harness/bench in Colab: {ratio['ratio'][0]:.3f})")
    print("versions in Colab:", report.get("versions_after_install"))
    print("next, on each machine: make bench-suite && uv run python scripts/colab_factor.py")
    return 0


def colab_harness_ratio(report: dict, source: Path) -> dict | None:
    """Harness/bench ratio of the same model.py, both measured in Colab (one point).

    Read by tsclf.evaluation.harness_ratio(..., "colab") with the Colab bench latency.
    """
    bench, harness = report.get("model_bench"), report.get("harness_val")
    if not bench or not harness or harness.get("status") != "ok":
        return None
    t_bench = float(bench["mean_us"])
    t_harness = float(harness["latency_s"]["mean"]) * 1e6
    return {
        "model": "ratio(t_bench_colab) interpolated in log(t_bench); constant outside the range",
        "bench_us": [t_bench],
        "ratio": [t_harness / t_bench],
        "valid_bench_range_us": [t_bench, t_bench],
        "points": [
            {
                "model_path": bench.get("path"),
                "git_sha": report.get("git_sha"),
                "bench_mean_us": t_bench,
                "bench_repeat_means_us": bench.get("repeat_means_us"),
                "harness_mean_us": t_harness,
                "harness_source": "file:data/val.npz",
                "n_scored": harness.get("n_scored"),
            }
        ],
        "measured_on": "colab",
        "source": source.relative_to(EXPERIMENTS.parent).as_posix(),
        "caveat": "single point: the ratio may depend on t_bench (locally the extra harness "
        "cost is a saturating additive term); add probes in Colab to map it",
    }


if __name__ == "__main__":
    sys.exit(main())
