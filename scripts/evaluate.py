"""Evaluate a model in-process: score_hat (+CI) on val_shifted and val, plus latency.

    uv run python scripts/evaluate.py --model model.py [--register 20261101-foo] [--final]

score_hat = sqrt(N/8) * Q with N = min(60 / t, N_max) and
t = t_bench * r_harness(t_bench) * f_Colab (experiments/harness_latency_factor.json: ratio
interpolated over measured probes; colab_latency_factor.json; 1.0 with a warning if missing).
N_max is an upper bound (speed of light); score_hat is also reported for the pessimistic
N_max scenarios. ``--final`` adds test_demo (400 samples, CI ~ +-5 pp): a final
sanity check, never a selection criterion. With ``--register`` the per-sample predictions
are saved to experiments/preds/<id>.npz for scripts/compare.py, plus the per-sample class
scores if the model has the optional ``logits(x)`` method (``tsclf.evaluation.logits_dataset``).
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

from tsclf.evaluation import (  # noqa: E402
    colab_latency,
    data_versions,
    dataset_metrics,
    logits_dataset,
    n_max,
    n_max_scenarios,
    predict_dataset,
)
from tsclf.metrics.latency import (  # noqa: E402
    bench_predict,
    load_warning,
    machine_id,
    system_load,
)
from tsclf.metrics.score import class_rates, confusion_from_predictions, score_hat  # noqa: E402
from tsclf.modelio import load_model  # noqa: E402
from tsclf.paths import DATA, EXPERIMENTS, RESULTS, add_contest_to_path  # noqa: E402
from tsclf.registry import register_run  # noqa: E402

add_contest_to_path()
from competition_api import Sample, load_dataset  # noqa: E402

DATASETS = {"val_shifted": "val_shifted.npz", "val": "val.npz", "test_demo": "test_demo.npz"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", type=Path, default=Path("model.py"))
    ap.add_argument("--final", action="store_true", help="also evaluate test_demo (sanity only)")
    ap.add_argument("--n-bench", type=int, default=20_000, help="timed calls per repeat")
    ap.add_argument("--bench-repeats", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--register", metavar="RUN_ID")
    ap.add_argument("--hypothesis", default="")
    ap.add_argument("--notes", default="")
    ap.add_argument("--decision", default="pending")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-figures", action="store_true", help="skip the summary figures")
    args = ap.parse_args(argv)
    names = ["val_shifted", "val"] + (["test_demo"] if args.final else [])

    cwd = Path.cwd()
    model_path = args.model.resolve()
    t0 = time.perf_counter()
    model = load_model(model_path)
    setup_s = time.perf_counter() - t0
    os.chdir(cwd)

    versions = data_versions()
    if versions["val_shifted.npz"] == versions["val.npz"]:
        raise SystemExit(
            "data/val_shifted.npz is an unshifted copy of val.npz: run "
            "`uv run python scripts/make_val_shifted.py` (or `make data`) first"
        )
    sets = {name: load_dataset(DATA / DATASETS[name]) for name in names}
    bench_ds = sets["val_shifted"]
    idx = np.random.default_rng(0).permutation(len(bench_ds))[:2000]
    samples = [Sample(np.array(bench_ds.series[j]), bench_ds.meta_at(int(j))) for j in idx]
    load_before = system_load()
    latency = bench_predict(model, samples, args.n_bench, repeats=args.bench_repeats)
    load_after = system_load()
    loads = [v for v in (load_before, load_after) if v is not None]
    latency["load_avg_1m"] = max(loads) if loads else None
    latency["load_warning"] = load_warning(latency["load_avg_1m"])
    if latency["load_warning"]:
        print(
            f"WARNING: system load {latency['load_avg_1m']:.1f} on {os.cpu_count()} CPUs during "
            "the bench: latency and score_hat are probably inflated; re-run on an idle machine"
        )
    if (latency.get("repeat_rel_sd") or 0) > 0.05:
        print(
            f"WARNING: bench repeats differ by {latency['repeat_rel_sd']:.0%} (sd/mean): "
            "the machine was not quiet; the latency CI widens accordingly"
        )
    lat_est = colab_latency(latency["mean_us"], latency["repeat_means_us"])
    t_repeats_s, log_sd = lat_est["t_repeats_s"], lat_est["log_sd"]

    per_set, preds = {}, {}
    for name, ds in sets.items():
        preds[name] = predict_dataset(model, ds)
        y = np.asarray(ds.labels)
        per_set[name] = dataset_metrics(y, preds[name], t_repeats_s, args.n_boot, log_sd)
    p = per_set["val_shifted"]
    a, e = class_rates(
        confusion_from_predictions(np.asarray(bench_ds.labels), preds["val_shifted"])
    )
    t_point = lat_est["t_point_s"]
    by_nmax = {k: score_hat(a, e, t_point, v) for k, v in n_max_scenarios().items()}
    t_add = lat_est["t_point_additive_s"]
    score_additive = score_hat(a, e, t_add, n_max())

    metrics = {
        "score_hat": p["score_hat"],
        "score_hat_ci": p["score_hat_ci"],
        "score_hat_by_n_max": by_nmax,
        "primary_dataset": "val_shifted",
        "min_class_acc": p["min_class_acc"],
        "min_T_k": p["min_T_k"],
        "a_k": p["a_k"],
        "latency_local_us": latency,
        "latency_colab_us": t_point * 1e6,
        "latency_colab_us_additive": t_add * 1e6,
        "score_hat_harness_additive": score_additive,
        "machine": machine_id(),
        "harness_ratio": lat_est["harness_ratio"],
        "harness_ratio_source": lat_est["harness_ratio_source"],
        "harness_ratio_calibrated": lat_est["harness_calibrated"],
        "harness_ratio_extrapolated": lat_est["harness_extrapolated"],
        "colab_factor": lat_est["colab_factor"],
        "colab_factor_calibrated": lat_est["colab_calibrated"],
        "n_max": n_max(),
        "setup_s": setup_s,
        "data_versions": versions,
        "datasets": per_set,
    }
    out = RESULTS / "eval" / f"{args.register or model_path.parent.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    flags = (
        (" r_harness UNCALIBRATED" if not lat_est["harness_calibrated"] else "")
        + (" r_harness EXTRAPOLATED" if lat_est["harness_extrapolated"] else "")
        + ("" if lat_est["colab_calibrated"] else " f_Colab UNCALIBRATED")
    )
    print(
        f"model {args.model}  setup {setup_s:.2f} s  machine {metrics['machine']}  "
        f"r_harness {lat_est['harness_ratio']:.3f} ({lat_est['harness_ratio_source']})  "
        f"f_Colab {lat_est['colab_factor']:.2f}{flags}"
    )
    lat = latency
    print(
        f"latency bench: mean {lat['mean_us']:.2f} us (repeat sd {lat['repeat_rel_sd'] or 0:.1%})"
        f"  p50 {lat['p50_us']:.2f}  p99 {lat['p99_us']:.2f}  max {lat['max_us']:.1f}"
        f"  -> Colab harness est. {t_point * 1e6:.2f} us"
    )
    print(f"{'dataset':<12} {'n':>6} {'acc':>6} {'min a_k':>8} {'min T_k':>8}  score_hat [CI95]")
    for name, m in per_set.items():
        lo, hi = m["score_hat_ci"]
        print(
            f"{name:<12} {m['n']:>6} {m['accuracy']:>6.3f} {m['min_class_acc']:>8.3f} "
            f"{m['min_T_k']:>8.2f}  {m['score_hat']:>8.2f} [{lo:.2f}, {hi:.2f}]"
        )
    print(
        f"harness cost as fixed extra us instead of a ratio: Colab {t_add * 1e6:.2f} us -> "
        f"score_hat {score_additive:.2f}"
    )
    print("score_hat by N_max scenario: " + "  ".join(f"{k} {v:.2f}" for k, v in by_nmax.items()))
    print("a_k (val_shifted): " + " ".join(f"{x:.3f}" for x in p["a_k"]))
    print(f"wrote {out}")
    if args.register:
        pred_path = EXPERIMENTS / "preds" / f"{args.register}.npz"
        metrics["preds_file"] = str(pred_path.relative_to(EXPERIMENTS.parent))
        config = {"model": str(args.model), "datasets": names, "n_bench": args.n_bench}
        path = register_run(  # raises (exists / dirty tree) BEFORE anything else is written
            args.register,
            metrics,
            config,
            "model",
            args.hypothesis,
            args.decision,
            args.notes,
            args.force,
            args.allow_dirty,
        )
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        versions = metrics["data_versions"]
        logits = {k: logits_dataset(model, sets[k]) for k in preds}  # optional model.logits
        logits = {k: v for k, v in logits.items() if v is not None}
        np.savez_compressed(  # raw bench numbers: compare.py rescales with current calibrations
            pred_path,
            bench_mean_us=np.float64(latency["mean_us"]),
            bench_repeat_means_us=np.asarray(latency["repeat_means_us"]),
            data_versions=np.array(json.dumps(versions)),
            machine=np.array(metrics["machine"]),
            **{f"y_pred__{k}": v.astype(np.int8) for k, v in preds.items()},
            **{f"y_true__{k}": np.asarray(sets[k].labels, dtype=np.int8) for k in preds},
            **{f"logits__{k}": v for k, v in logits.items()},
        )
        if logits:
            print(f"saved per-sample logits for {', '.join(logits)}")
        print(f"registered {path}\nwrote {pred_path}")
    if not args.no_figures:
        try:  # a figure must never lose a registered run or its metrics
            write_figures(args, metrics, out.stem)
        except Exception as exc:
            print(
                f"WARNING: figures not written ({type(exc).__name__}: {exc}); "
                "redraw with `make figures`"
            )
    return 0


def write_figures(args, metrics: dict, name: str) -> None:
    """Summary figure of this evaluation (+ the leaderboard figure if it was registered)."""
    from tsclf.registry import RUNS, git_state, write_leaderboard
    from tsclf.report import runs as report

    report.use_agg()

    if args.register:
        record = json.loads((RUNS / f"{args.register}.json").read_text(encoding="utf-8"))
        fig = report.write_run_figure(record)
        board = report.write_leaderboard_figure()
        write_leaderboard()  # refresh the figure links of the markdown leaderboard
        print(f"wrote {fig}\nwrote {board}")
    else:
        record = {
            "id": name,
            "date": dt.datetime.now().isoformat(timespec="seconds"),
            "decision": "unregistered",
            "metrics": metrics,
            **git_state(),
        }
        print(f"wrote {report.write_run_figure(record, report.eval_figure_path(name))}")


if __name__ == "__main__":
    sys.exit(main())
