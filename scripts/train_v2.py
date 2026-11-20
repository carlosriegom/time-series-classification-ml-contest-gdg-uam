"""Train v2 models (features generated from a specification) and select them on ``dev``.

    uv run python scripts/train_v2.py --config configs/model_v2_v7e.yaml             # dev report
    uv run python scripts/train_v2.py --config configs/model_v2_v7e.yaml --seeds 0 1 2
    uv run python scripts/train_v2.py --config configs/model_v2_v7e.yaml --export <folder>

Pipeline (same recipe family as scripts/train_v1.py):
  1. Fit rows = train split minus the calib hold-out (``calib_split``). Training copies from the
     config: ``{clean: true}`` (channel swaps undone) and ``{noise_factor, seed}`` (shift v1 with
     its noise scaled; other parameters from configs/shift_v1.yaml).
  2. Features = ``tsclf.features.v2.features_batch`` for the specification: exactly what the
     generated kernel computes. Cached in data/cache by (spec hash, copy).
  3. sklearn MLP 1 x H (training only); standardisation folded into layer 1; W1/W2 rounded to
     float32 (what model.py stores) BEFORE anything is evaluated.
  4. ``dev`` (``tsclf.alt.devset``): uniform-prior logits -> ``dev_report`` with
     cross-fitted decision biases, at the Colab latency estimated for THIS specification
     (``tsclf.features.v2_price``), so every variant pays its own latency in the same currency.
  5. ``--export``: decision biases on all of dev (as v1), weights.npz + config.json (with the
     specification and its hash) + MODEL_CARD.md. ``val_shifted`` and ``test_demo`` are never
     read here.
Results go to experiments/dev/<config name>.json.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from tsclf.alt.devset import build_dev, dev_hash, dev_report  # noqa: E402
from tsclf.data.shift import remove_channel_swaps  # noqa: E402
from tsclf.data.shift_v1 import ShiftV1Params, apply_shift_v1  # noqa: E402
from tsclf.data.splits import calib_split  # noqa: E402
from tsclf.decision.policy import fit_coordinate_ascent  # noqa: E402
from tsclf.decision.refit import fallback_class, per_class_recall  # noqa: E402
from tsclf.features.v2 import features_batch, normalize_spec, spec_hash, v1_spec  # noqa: E402
from tsclf.features.v2_price import colab_estimate  # noqa: E402
from tsclf.paths import DATA, EXPERIMENTS, REPO, add_contest_to_path  # noqa: E402

add_contest_to_path()
from competition_api import load_dataset  # noqa: E402

CACHE = DATA / "cache"
MLP_DEFAULTS = {
    "alpha": 1e-4,
    "batch_size": 512,
    "learning_rate_init": 2e-3,
    "max_iter": 60,
    "early_stopping": True,
    "n_iter_no_change": 6,
}


def load_spec(value) -> list:
    """The specification of a config: ``"v1"``, a path to a JSON list, or an inline list."""
    if value == "v1":
        return v1_spec()
    if isinstance(value, str):
        return json.loads((REPO / value).read_text())
    return value


def _key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:12]


def cached_features(spec, name: str, make_series) -> np.ndarray:
    """Features of ``make_series()`` (series, sample_rate) for ``spec``, cached by name + hash."""
    path = CACHE / f"feat_{name}_{spec_hash(spec)[:12]}.npy"
    if path.exists():
        return np.load(path)
    series, sr = make_series()
    X = features_batch(series, sr, spec).astype(np.float32)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, X)
    return X


def training_set(cfg: dict, spec, extra_val: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Features and labels of the training copies. ``extra_val``: the fit rows plus the ``val``
    rows (lever F: final refit; val_shifted, derived from val, can no longer judge it)."""
    ds = load_dataset(DATA / "train_100k.npz")
    splits = np.load(DATA / "splits.npz")
    fit_idx, _ = calib_split(splits["train_idx"], cfg["split_seed"])
    if extra_val:
        fit_idx = np.sort(np.concatenate([fit_idx, splits["val_idx"]]))
    y_fit = np.asarray(ds.labels).astype(np.int64)[fit_idx]
    meta = {k: np.asarray(v)[fit_idx] for k, v in ds.meta.items()}
    shift_cfg = yaml.safe_load((REPO / cfg["shift_config"]).read_text())
    params = ShiftV1Params.from_dict(shift_cfg["params"])
    if int(shift_cfg.get("seed", 1)) in [int(c.get("seed", -1)) for c in cfg["train_copies"]]:
        raise SystemExit("a training copy uses the val_shifted seed")
    S_fit = None
    Xs = []
    for copy in cfg["train_copies"]:
        name = "fit_" + _key(cfg["split_seed"], copy, shift_cfg["params"])
        if extra_val:
            name = "fitval_" + _key(cfg["split_seed"], copy, shift_cfg["params"], "val")

        def make(copy=copy):
            nonlocal S_fit
            if S_fit is None:
                S_fit = np.asarray(ds.series[fit_idx])
            if copy.get("clean"):
                return remove_channel_swaps(S_fit, y_fit)[0], meta["sample_rate"]
            p = dataclasses.replace(
                params, noise_scale=[s * float(copy["noise_factor"]) for s in params.noise_scale]
            )
            s, m = apply_shift_v1(S_fit, y_fit, meta, p, seed=int(copy["seed"]))
            return s, m["sample_rate"]

        Xs.append(cached_features(spec, name, make))
    return np.vstack(Xs), np.concatenate([y_fit] * len(Xs))


def fit_mlp(X, y, hidden: int, seed: int, mlp_cfg: dict):
    """Folded float32-exact weights (W1, b1, W2, b2_raw) and the training prior."""
    from sklearn.neural_network import MLPClassifier

    # float32 like scripts/train_v1.py (sklearn then trains in float32): same numerics as v1
    X = np.asarray(X, dtype=np.float32)
    mu = X.mean(0)
    sd = X.std(0) + np.float32(1e-6)
    Z = (X - mu) / sd
    mu, sd = mu.astype(np.float64), sd.astype(np.float64)
    mlp = MLPClassifier(hidden_layer_sizes=(hidden,), random_state=seed, **mlp_cfg)
    mlp.fit(Z, y)
    W1, W2 = mlp.coefs_
    b1, b2 = mlp.intercepts_
    W1f = (W1 / sd[:, None]).astype(np.float32).astype(np.float64)  # float32-exact
    b1f = (b1 - (mu / sd) @ W1).astype(np.float64)
    W2f = W2.astype(np.float32).astype(np.float64)
    prior = np.bincount(y, minlength=8) / len(y)
    return {"W1": W1f, "b1": b1f, "W2": W2f, "b2": b2.astype(np.float64)}, prior, mlp.n_iter_


def uniform_logits(X, w, prior) -> np.ndarray:
    h = np.maximum(X.astype(np.float64) @ w["W1"] + w["b1"], 0.0)
    return h @ w["W2"] + w["b2"] - np.log(prior)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", help="MLP seeds (default: the config's)")
    ap.add_argument("--export", type=Path, help="write the artifact here (first seed)")
    ap.add_argument("--no-price", action="store_true", help="assume the v1 latency (27.8 us)")
    ap.add_argument(
        "--extra-val",
        action="store_true",
        help="also train on the val rows (lever F; val_shifted can no longer evaluate the model)",
    )
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())
    if cfg.get("model") != "v2":
        raise SystemExit(f"{args.config}: expected `model: v2`")
    spec = normalize_spec(load_spec(cfg["features"]))
    hidden = int(cfg["hidden"])
    mlp_cfg = {**MLP_DEFAULTS, **(cfg.get("mlp") or {})}
    seeds = args.seeds or [int(cfg.get("seed", 0))]

    t0 = time.perf_counter()
    X, y = training_set(cfg, spec, args.extra_val)
    dev = build_dev()
    X_dev = cached_features(
        spec, f"dev_{dev_hash()}", lambda: (dev["series"], dev["meta"]["sample_rate"])
    )
    y_dev = np.asarray(dev["labels"], dtype=np.int64)
    print(f"features: train {X.shape}, dev {X_dev.shape} in {time.perf_counter() - t0:.0f} s")

    if args.no_price:
        price = {"t_colab_est_us": 27.77, "note": "not priced"}
    else:
        idx = np.random.default_rng(0).permutation(len(y_dev))[:300]
        Xs = np.ascontiguousarray(dev["series"][idx])
        Xs.setflags(write=False)
        price = colab_estimate(spec, hidden, Xs, np.asarray(dev["meta"]["sample_rate"])[idx])
    t_bar = float(price["t_colab_est_us"])
    nan = float("nan")
    print(
        f"price: F={len(X[0])} H={hidden}  local compute {price.get('compute_us', nan):.3f} us"
        f" (v1 {price.get('v1_compute_us', nan):.3f})  -> Colab est. {t_bar:.2f} us"
        f"   compile {price.get('compile_s', nan):.1f} s"
    )

    runs = []
    for seed in seeds:
        t1 = time.perf_counter()
        w, prior, n_iter = fit_mlp(X, y, hidden, seed, mlp_cfg)
        rep = dev_report(uniform_logits(X_dev, w, prior), y_dev, dev["row_id"], t_bar)
        rep.update(seed=seed, epochs=int(n_iter), fit_s=time.perf_counter() - t1)
        runs.append((rep, w, prior))
        print(
            f"seed {seed}: score_hat {rep['score_hat']:7.2f}  Q {rep['Q']:.4f}  "
            f"min a_k {rep['min_a_k']:.3f}  AUC 6v7 {rep['auc']['6v7']:.3f} "
            f"0v3 {rep['auc']['0v3']:.3f}  ({n_iter} epochs, {rep['fit_s']:.0f} s)"
        )
    sh = np.array([r[0]["score_hat"] for r in runs])
    q = np.array([r[0]["Q"] for r in runs])
    a = np.array([r[0]["a_k"] for r in runs])
    summary = {
        "score_hat_mean": float(sh.mean()),
        "score_hat_sd": float(sh.std(ddof=1)) if len(sh) > 1 else None,
        "Q_mean": float(q.mean()),
        "a_k_mean": a.mean(0).round(4).tolist(),
        "auc_6v7_mean": float(np.mean([r[0]["auc"]["6v7"] for r in runs])),
        "auc_0v3_mean": float(np.mean([r[0]["auc"]["0v3"] for r in runs])),
    }
    print(
        f"mean over {len(runs)} seed(s): score_hat {summary['score_hat_mean']:.2f}"
        + (f" ± {summary['score_hat_sd']:.2f}" if summary["score_hat_sd"] else "")
        + f"  Q {summary['Q_mean']:.4f}  a_k {summary['a_k_mean']}"
    )
    out = EXPERIMENTS / "dev" / f"{args.config.stem}{'_extra_val' if args.extra_val else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "config": str(args.config),
                "extra_val": bool(args.extra_val),
                "date": dt.datetime.now().isoformat(timespec="seconds"),
                "spec_hash": spec_hash(spec),
                "n_features": int(X.shape[1]),
                "hidden": hidden,
                "train_rows": len(y),
                "dev_hash": dev_hash(),
                "price": price,
                "summary": summary,
                "runs": [r[0] for r in runs],
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {out}")

    if args.export:
        rep, w, prior = runs[0]
        z = uniform_logits(X_dev, w, prior)
        policy = fit_coordinate_ascent(z, y_dev, t_bar=t_bar * 1e-6)
        pred = policy.predict(z)
        b2 = w["b2"] - np.log(prior) + policy.log_bias
        art = REPO / args.export if not args.export.is_absolute() else args.export
        art.mkdir(parents=True, exist_ok=True)
        np.savez(art / "weights.npz", W1=w["W1"], b1=w["b1"], W2=w["W2"], b2=b2)
        config = {
            "model": f"v2-mlp{hidden}",
            "features": spec,
            "features_hash": spec_hash(spec),
            "n_features": int(X.shape[1]),
            "hidden": hidden,
            "fallback_class": fallback_class(y_dev, pred),
            "seed": int(rep["seed"]),
            "train_config": str(args.config),
            "train_extra_val": bool(args.extra_val),
            "train_rows": len(y),
            "decision_log_bias": policy.log_bias.round(4).tolist(),
            "calib_shifted_acc": float(np.mean(pred == y_dev)),
            "calib_shifted_a_k": per_class_recall(y_dev, pred).round(4).tolist(),
            "dev_report_crossfit": {k: rep[k] for k in ("score_hat", "Q", "a_k", "auc")},
            "t_colab_est_us": t_bar,
        }
        if cfg.get("kernel_options"):  # the latency variant the artifact is delivered with
            config["kernel_options"] = dict(cfg["kernel_options"])
        (art / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        (art / "MODEL_CARD.md").write_text(
            f"# Model card: {config['model']}\n\n"
            f"- **Features:** {config['n_features']} generated from the specification in "
            f"`config.json` (`tsclf.features.v2`, hash {config['features_hash'][:12]}).\n"
            f"- **Model:** MLP 1x{hidden} ReLU (sklearn for training only), standardisation "
            "folded into layer 1, W1/W2 float32-exact, logit adjustment + per-class decision "
            "biases folded into layer 2.\n"
            f"- **Training data:** fit rows of our train split"
            f"{' plus the val rows' if args.extra_val else ''}, copies: {cfg['train_copies']}.\n"
            "- **Decision biases:** coordinate ascent on the calib hold-out perturbed with the "
            "shift model v1 (dev, seeds 101-105).\n"
            f"- **dev (cross-fitted biases):** score_hat {rep['score_hat']:.1f} at "
            f"{t_bar:.1f} us (estimated Colab latency).\n"
            "- **Inference dependencies:** numpy, numba.\n"
            f"- **Retrain:** `uv run python scripts/train_v2.py --config {args.config} "
            f"--export {args.export}{' --extra-val' if args.extra_val else ''}`.\n"
        )
        print(f"exported {art}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
