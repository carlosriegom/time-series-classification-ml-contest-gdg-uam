"""Cross-fitted validation of the shift model v1 against v0 (experiment 20261110-shift-v1).

    uv run python scripts/shift_crossfit.py [--splits 50] [--write-config] [--register]

Protocol (pre-registered in experiments/prereg/20261110-shift-v1.md): for each of ``--splits``
stratified halves A/B of test_demo (25 per class each), estimate the v1 parameters on A only,
build val_shifted v1 from a fixed val subsample (400 per class) and measure on B, paired with the
current val_shifted v0 on the same rows:
  M1  adversarial AUC (val_shifted vs B, 200 class-balanced rows each, every describe column but
      sample_rate, 5-fold gradient boosting);
  M2  proxy fidelity error: mean_k |a_k(val_shifted) - a_k(B)|, averaged over three reference
      models (v0, a GBM with shortcut features, a GBM on genuine features only);
  M3  ranking agreement: share of the 3 model pairs ordered alike by mean recall.
``--write-config`` estimates the final v1 parameters on all 400 samples (configs/shift_v1.yaml).
``--register`` writes experiments/runs/20261110-shift-v1.json (clean tree required) and the
summary figure experiments/figs/20261110-shift-v1.png.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from tsclf.data.shift import remove_channel_swaps, shift_batch
from tsclf.data.shift_v1 import apply_shift_v1, estimate_shift_v1
from tsclf.eda import clean, compare, stats
from tsclf.eda.data import Split
from tsclf.evaluation import data_versions
from tsclf.paths import DATA, EXPERIMENTS, REPO, add_contest_to_path

add_contest_to_path()
from competition_api import Sample, load_dataset  # noqa: E402

RUN_ID = "20261110-shift-v1"
CONFIG = REPO / "configs" / "shift_v1.yaml"
K = 8
VAL_PER_CLASS, EST_PER_CLASS, REF_PER_CLASS, HALF = 400, 63, 1500, 25
QUALITY = ("nanfrac", "ngaps", "maxz", "nspikes")


def meta_of(ds, rows) -> dict:
    return {k: np.asarray(v)[rows] for k, v in ds.meta.items()}


def stratified(labels: np.ndarray, pool: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(
        np.concatenate(
            [rng.choice(pool[labels[pool] == k], per_class, replace=False) for k in range(K)]
        )
    )


def as_split(name, series, labels, meta) -> Split:
    meta = {k: np.asarray(v) for k, v in meta.items()}
    meta["group"] = meta["group"].astype(str)
    return Split(
        name, np.asarray(series, np.float32), np.asarray(labels), meta, np.arange(len(labels))
    )


def describe(split: Split, unswap: bool = False) -> pd.DataFrame:
    return stats.describe(clean.prepare(split, unswap=unswap))


def recall(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.array([np.mean(pred[y == k] == k) for k in range(K)])


class References:
    """The three reference models: v0 (model.py), GBM with shortcuts, GBM on genuine features."""

    def __init__(self, train: Split):
        from sklearn.ensemble import HistGradientBoostingClassifier

        from tsclf.modelio import load_model

        cwd = os.getcwd()
        self.v0 = load_model(REPO / "model.py")
        os.chdir(cwd)
        d_raw, d_uns = describe(train), describe(train, unswap=True)
        self.all_cols = [c for c in stats.feature_columns(d_raw)]
        self.gen_cols = [
            c for c in self.all_cols if c not in ("level", "offz_c3") and not c.startswith(QUALITY)
        ]
        kw = {"max_iter": 300, "learning_rate": 0.08, "random_state": 0}
        self.gbm_short = HistGradientBoostingClassifier(**kw).fit(
            d_raw[self.all_cols], train.labels
        )
        self.gbm_gen = HistGradientBoostingClassifier(**kw).fit(d_uns[self.gen_cols], train.labels)

    def predict(self, split: Split, d: pd.DataFrame) -> dict[str, np.ndarray]:
        m = split.meta
        v0 = np.array(
            [
                self.v0.predict(
                    Sample(
                        split.series[j],
                        {
                            "sample_rate": float(m["sample_rate"][j]),
                            "group": str(m["group"][j]),
                            "level": float(m["level"][j]),
                        },
                    )
                )
                for j in range(len(split))
            ]
        )
        return {
            "v0": v0,
            "gbm_shortcuts": self.gbm_short.predict(d[self.all_cols]),
            "gbm_genuine": self.gbm_gen.predict(d[self.gen_cols]),
        }


def fidelity(y_v, preds_v, y_b, preds_b) -> tuple[float, dict, float]:
    """(M2 mean error, per-model errors, M3 ranking agreement)."""
    errs, acc_v, acc_b = {}, {}, {}
    for m in preds_v:
        rv, rb = recall(y_v, preds_v[m]), recall(y_b, preds_b[m])
        errs[m] = float(np.mean(np.abs(rv - rb)))
        acc_v[m], acc_b[m] = rv.mean(), rb.mean()
    names = list(preds_v)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]
    agree = np.mean(
        [np.sign(acc_v[a] - acc_v[b]) == np.sign(acc_b[a] - acc_b[b]) for a, b in pairs]
    )
    return float(np.mean(list(errs.values()))), errs, float(agree)


def summarize(df: pd.DataFrame) -> dict:
    out = {}
    for name, a, b in (
        ("err", "err_v0", "err_v1"),
        ("auc", "auc_v0", "auc_v1"),
        ("rank", "rank_v0", "rank_v1"),
    ):
        d = df[b] - df[a]
        out[name] = {
            "v0_mean": float(df[a].mean()),
            "v1_mean": float(df[b].mean()),
            "delta_mean": float(d.mean()),
            "delta_p2.5": float(d.quantile(0.025)),
            "delta_p97.5": float(d.quantile(0.975)),
            "share_v1_better": float((d < 0).mean() if name != "rank" else (d > 0).mean()),
        }
    out["primary_pass"] = out["err"]["delta_mean"] < 0 and out["err"]["share_v1_better"] >= 0.9
    out["secondary_pass"] = out["auc"]["delta_mean"] < 0 and out["auc"]["share_v1_better"] >= 0.9
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--splits", type=int, default=50)
    ap.add_argument("--write-config", action="store_true")
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite the registered run")
    ap.add_argument("--decision", default="pending")
    args = ap.parse_args(argv)
    t0 = time.time()
    tr, te = load_dataset(DATA / "train_100k.npz"), load_dataset(DATA / "test_demo.npz")
    va = load_dataset(DATA / "val.npz")
    y_tr, y_te, y_va = (np.asarray(d.labels) for d in (tr, te, va))
    train_idx = np.load(DATA / "splits.npz")["train_idx"]

    est = stratified(y_tr, train_idx, EST_PER_CLASS, seed=0)  # noise / rates baseline (train only)
    ref = stratified(y_tr, train_idx, REF_PER_CLASS, seed=1)  # reference GBMs (train only)
    vrows = stratified(y_va, np.arange(len(y_va)), VAL_PER_CLASS, seed=0)
    est_args = (np.asarray(tr.series[est]), y_tr[est], meta_of(tr, est))
    refs = References(as_split("train", tr.series[ref], y_tr[ref], meta_of(tr, ref)))
    print(f"reference models trained ({time.time() - t0:.0f} s)")

    test = as_split("test_demo", te.series, y_te, te.meta)
    d_te = describe(test)
    p_te = refs.predict(test, d_te)
    # v0 comparator rebuilt in memory exactly as scripts/make_val_shifted.py (shift v0, seed 1)
    # built it: data/val_shifted.npz may hold v1 by now and must not be read here.
    unswapped, _ = remove_channel_swaps(np.asarray(va.series), y_va)
    v0_series = shift_batch(unswapped, 1)[vrows]
    v0 = as_split("val_shifted", v0_series, y_va[vrows], meta_of(va, vrows))
    d_v0 = describe(v0)
    p_v0 = refs.predict(v0, d_v0)
    adv_cols = [c for c in stats.feature_columns(d_te) if c != "sample_rate"]
    va_series, va_meta = np.asarray(va.series[vrows]), meta_of(va, vrows)

    rows = []
    for s in range(args.splits):
        a_idx = stratified(y_te, np.arange(len(y_te)), HALF, seed=1000 + s)
        b_idx = np.setdiff1d(np.arange(len(y_te)), a_idx)
        params = estimate_shift_v1(
            np.asarray(te.series)[a_idx], meta_of(te, a_idx), *est_args, seed=s
        )
        xs, ms = apply_shift_v1(va_series, y_va[vrows], va_meta, params, seed=s)
        v1 = as_split("val_shifted_v1", xs, y_va[vrows], ms)
        d_v1 = describe(v1)
        p_v1 = refs.predict(v1, d_v1)
        p_b = {m: p[b_idx] for m, p in p_te.items()}
        bal = np.sort(
            np.concatenate(
                [
                    np.random.default_rng(s).choice(
                        np.flatnonzero(v1.labels == k), HALF, replace=False
                    )
                    for k in range(K)
                ]
            )
        )
        row = {"split": s}
        for tag, d_v, p_v in (("v0", d_v0, p_v0), ("v1", d_v1, p_v1)):
            adv = compare.adversarial(
                d_v.iloc[bal], d_te.iloc[b_idx], adv_cols, seed=s, importance=False
            )
            err, per_model, agree = fidelity(v1.labels, p_v, y_te[b_idx], p_b)
            row.update(
                {
                    f"auc_{tag}": adv["auc"],
                    f"err_{tag}": err,
                    f"rank_{tag}": agree,
                    **{f"err_{tag}_{m}": e for m, e in per_model.items()},
                }
            )
        row.update(
            {
                "noise_scale": float(np.mean(params.noise_scale)),
                "common_share": params.common_share,
                "spike_rate": params.spike_rate,
                "extra_gaps": params.extra_gaps_per_ch,
            }
        )
        rows.append(row)
        print(
            f"split {s:2d}: AUC v0 {row['auc_v0']:.3f} v1 {row['auc_v1']:.3f} | err v0 "
            f"{row['err_v0']:.3f} v1 {row['err_v1']:.3f} | rank v0 {row['rank_v0']:.2f} v1 "
            f"{row['rank_v1']:.2f} ({time.time() - t0:.0f} s)",
            flush=True,
        )

    df = pd.DataFrame(rows)
    summary = summarize(df)
    per_model = {
        f"{tag}_{m}": float(df[f"err_{tag}_{m}"].mean())
        for tag in ("v0", "v1")
        for m in ("v0", "gbm_shortcuts", "gbm_genuine")
    }
    print(json.dumps({**summary, "per_model_err": per_model}, indent=2))
    out = EXPERIMENTS / "crossfit" / f"{RUN_ID}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {out}")

    if args.write_config:
        write_config(te, est_args)
    if args.register:
        register(df, summary, per_model, args)
    return 0


def write_config(te, est_args) -> None:
    import yaml

    params = estimate_shift_v1(
        np.asarray(te.series), {k: np.asarray(v) for k, v in te.meta.items()}, *est_args, seed=0
    )
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# Shift model v1 (experiment {RUN_ID}): parameters estimated with the fixed rules of\n"
        "# tsclf.data.shift_v1 on all 400 test_demo samples. Regenerate with\n"
        "# `uv run python scripts/shift_crossfit.py --write-config`.\n"
    )
    body = yaml.safe_dump({"shift": "v1", "seed": 1, "params": params.to_dict()}, sort_keys=False)
    CONFIG.write_text(header + body, encoding="utf-8")
    print(f"wrote {CONFIG}")


def register(df, summary, per_model, args) -> None:
    from tsclf.registry import register_run
    from tsclf.report.runs import use_agg

    metrics = {
        "summary": f"cross-fitted shift v1 vs v0 over {len(df)} splits: "
        f"err {summary['err']['v0_mean']:.3f} -> {summary['err']['v1_mean']:.3f}, "
        f"AUC {summary['auc']['v0_mean']:.3f} -> {summary['auc']['v1_mean']:.3f}",
        **summary,
        "per_model_err": per_model,
        "per_split": df.round(4).to_dict("list"),
        "data_versions": {k: v for k, v in data_versions().items() if k != "val_shifted.npz"},
        "v0_comparator": "rebuilt in memory: remove_channel_swaps + shift_batch(seed=1) on val",
    }
    path = register_run(
        RUN_ID,
        metrics,
        {"splits": args.splits, "val_per_class": VAL_PER_CLASS, "half_per_class": HALF},
        kind="experiment",
        hypothesis="shift v1 (rules estimated on test-like data) is a better "
        "proxy of the test than v0",
        decision=args.decision,
        force=args.force,
    )
    print(f"registered {path}")
    use_agg()
    write_figure(df, summary)


def write_figure(df, summary) -> None:
    import matplotlib.pyplot as plt

    from tsclf.eda.plots import INK, MUTED, set_style
    from tsclf.report.figures import save

    set_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), layout="constrained")
    for ax, (name, label) in zip(
        axes[:2],
        (("err", "proxy fidelity error (M2)"), ("auc", "adversarial AUC vs B (M1)")),
        strict=True,
    ):
        ax.hist(df[f"{name}_v0"], 15, histtype="step", lw=1.6, color="#2a78d6", label="shift v0")
        ax.hist(df[f"{name}_v1"], 15, histtype="step", lw=1.6, color="#eb6834", label="shift v1")
        ax.set(
            xlabel=label,
            ylabel="splits",
            title=f"{label}: v1 better in {summary[name]['share_v1_better']:.0%} of splits",
        )
        ax.legend()
    models = ("v0", "gbm_shortcuts", "gbm_genuine")
    x = np.arange(len(models))
    for i, (tag, col) in enumerate((("v0", "#2a78d6"), ("v1", "#eb6834"))):
        ax = axes[2]
        ax.bar(
            x + (i - 0.5) * 0.38,
            [df[f"err_{tag}_{m}"].mean() for m in models],
            0.36,
            color=col,
            label=f"shift {tag}",
        )
    axes[2].set_xticks(x, ["model v0", "GBM with shortcuts", "GBM genuine"])
    axes[2].set(
        ylabel="mean |a_k(val_shifted) - a_k(B)|", title="Fidelity error per reference model"
    )
    axes[2].legend()
    axes[2].axhline(0, color=MUTED, lw=1)
    fig.suptitle(
        f"{RUN_ID}: cross-fitted over {len(df)} test_demo splits", x=0.01, ha="left", color=INK
    )
    print(f"wrote {save(fig, EXPERIMENTS / 'figs' / f'{RUN_ID}.png')}")


if __name__ == "__main__":
    sys.exit(main())
