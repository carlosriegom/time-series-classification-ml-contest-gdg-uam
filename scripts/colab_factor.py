"""Local -> Colab latency factor of THIS machine from two reference-suite JSONs.

    uv run python scripts/colab_factor.py            # local_<this machine>.json vs colab.json
    uv run python scripts/colab_factor.py --local experiments/latency_reference/local_<m>.json

The factor depends on the local hardware, so experiments/colab_latency_factor.json keeps one entry
per machine (``machines[<machine_id>]``, see tsclf.metrics.latency.machine_id) and this script
only adds or replaces the entry of the machine that produced ``--local``. Each entry holds the
colab/local ratio of every suite test (mean and p50) and the factor = median of the per-test mean
ratios. tsclf.evaluation.colab_factor picks the entry of the machine running the evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from tsclf.metrics.latency import local_suite_path, machine_id
from tsclf.paths import EXPERIMENTS, REPO


def _rel(p: Path) -> str:
    p = p.resolve()
    return p.relative_to(REPO).as_posix() if p.is_relative_to(REPO) else str(p)


def machine_entry(local: dict, colab: dict, local_file: str, colab_file: str) -> dict:
    per_test = {}
    for name in sorted(set(local["suite"]) & set(colab["suite"])):
        lo, co = local["suite"][name], colab["suite"][name]
        per_test[name] = {
            "local_mean_us": lo["mean_us"],
            "colab_mean_us": co["mean_us"],
            "ratio_mean": co["mean_us"] / lo["mean_us"],
            "ratio_p50": co["p50_us"] / lo["p50_us"],
        }
    ratios = np.array([v["ratio_mean"] for v in per_test.values()])
    return {
        "factor": float(np.median(ratios)),
        "factor_min": float(ratios.min()),
        "factor_max": float(ratios.max()),
        # spread of log-ratios across tests: a rough relative uncertainty of the factor
        "log_sd": float(np.std(np.log(ratios), ddof=1)) if len(ratios) > 1 else None,
        "per_test": per_test,
        "local": {"file": local_file, "git_sha": local.get("git_sha"), **local["environment"]},
        "colab": {"file": colab_file, "git_sha": colab.get("git_sha"), **colab["environment"]},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--local", type=Path, default=None, help="default: this machine's suite")
    ap.add_argument("--colab", type=Path, default=EXPERIMENTS / "latency_reference" / "colab.json")
    ap.add_argument("--out", type=Path, default=EXPERIMENTS / "colab_latency_factor.json")
    args = ap.parse_args(argv)
    local_path = args.local or local_suite_path()
    if not local_path.exists():
        raise SystemExit(f"{local_path} not found: run `make bench-suite` on this machine first")
    local, colab = (json.loads(p.read_text(encoding="utf-8")) for p in (local_path, args.colab))
    mid = machine_id(local["environment"])
    entry = machine_entry(local, colab, _rel(local_path), _rel(args.colab))

    out = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    if "machines" not in out:  # legacy single-machine file -> keep it under its own machine
        legacy = out
        out = {"machines": {}}
        if "factor" in legacy and "local" in legacy:
            out["machines"][machine_id(legacy["local"])] = legacy
    previous = out["machines"].get(mid, {})
    for key in [k for k in previous if k.startswith("factor_model")]:
        entry[key] = previous[key]  # model-path calibration: not derived from the suite
    out["machines"][mid] = entry
    out["machines"] = dict(sorted(out["machines"].items()))
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    lo, hi = entry["factor_min"], entry["factor_max"]
    print(f"{mid}: factor {entry['factor']:.3f} [{lo:.2f}, {hi:.2f}]")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
