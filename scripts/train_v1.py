"""Train the v1 model: shortcut-free numba features -> small MLP, exported to artifacts/v1/.

    uv run python scripts/train_v1.py --config configs/model_v1.yaml

Pipeline
  1. Fit rows = train split minus the calib hold-out (tsclf.data.splits.calib_split).
  2. Features (tsclf.features.v1) on a clean copy (channel swaps undone) and on copies
     perturbed with the shift model v1 at other noise levels than val_shifted.
  3. sklearn MLPClassifier (training only; never imported at inference).
  4. Logit adjustment: subtract log(train class prior) -> uniform-prior posteriors.
  5. Decision biases by coordinate ascent on the calib hold-out perturbed with the shift v1
     (several draws, pooled), as in experiment 20261110-decision-bias-v1.
  6. Export weights.npz + config.json + MODEL_CARD.md.
val_shifted and test_demo are never read here.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from sklearn.neural_network import MLPClassifier

from tsclf.data.shift import remove_channel_swaps
from tsclf.data.shift_v1 import ShiftV1Params, apply_shift_v1
from tsclf.data.splits import calib_split
from tsclf.decision.policy import fit_coordinate_ascent
from tsclf.decision.refit import fallback_class, per_class_recall
from tsclf.features.v1 import N_FEATURES, features_batch
from tsclf.paths import DATA, REPO, add_contest_to_path

add_contest_to_path()
from competition_api import load_dataset  # noqa: E402

OUT = REPO / "artifacts" / "v1"  # never artifacts/current: the delivered model is v2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if cfg.get("model") != "v1" or cfg.get("features") != "v1":
        raise SystemExit(f"{args.config}: expected `model: v1` and `features: v1`")
    seed, hidden = int(cfg["seed"]), int(cfg["hidden"])
    shift_cfg = yaml.safe_load((REPO / cfg["shift_config"]).read_text(encoding="utf-8"))
    params = ShiftV1Params.from_dict(shift_cfg["params"])
    val_seed = int(shift_cfg.get("seed", 1))
    used = [int(c["seed"]) for c in cfg["train_copies"]] + list(cfg["decision"]["shift_seeds"])
    if val_seed in used or len(set(used)) != len(used):
        raise SystemExit("shift seeds must be distinct and differ from the val_shifted seed")

    ds = load_dataset(DATA / "train_100k.npz")
    fit_idx, cal_idx = calib_split(np.load(DATA / "splits.npz")["train_idx"], cfg["split_seed"])
    labels = np.asarray(ds.labels).astype(np.int64)
    meta = {k: np.asarray(v) for k, v in ds.meta.items()}
    sub = lambda i: {k: v[i] for k, v in meta.items()}  # noqa: E731

    t0 = time.perf_counter()
    S_fit, y_fit, m_fit = np.asarray(ds.series[fit_idx]), labels[fit_idx], sub(fit_idx)
    X = [features_batch(remove_channel_swaps(S_fit, y_fit)[0], m_fit)]
    for copy in cfg["train_copies"]:
        p = dataclasses.replace(
            params, noise_scale=[s * float(copy["noise_factor"]) for s in params.noise_scale]
        )
        s, m = apply_shift_v1(S_fit, y_fit, m_fit, p, seed=int(copy["seed"]))
        X.append(features_batch(s, m))
    X = np.vstack(X)
    y = np.concatenate([y_fit] * (1 + len(cfg["train_copies"])))
    S_cal, y_cal1, m_cal = np.asarray(ds.series[cal_idx]), labels[cal_idx], sub(cal_idx)
    X_cal = []
    for s_seed in cfg["decision"]["shift_seeds"]:
        s, m = apply_shift_v1(S_cal, y_cal1, m_cal, params, seed=int(s_seed))
        X_cal.append(features_batch(s, m))
    X_cal = np.vstack(X_cal)
    y_cal = np.concatenate([y_cal1] * len(cfg["decision"]["shift_seeds"]))
    print(f"features {X.shape} + calib {X_cal.shape} in {time.perf_counter() - t0:.0f} s")

    mu = X.mean(0)
    sd = X.std(0) + 1e-6
    Z, Z_cal = (X - mu) / sd, (X_cal - mu) / sd
    t0 = time.perf_counter()
    mlp = MLPClassifier(
        hidden_layer_sizes=(hidden,),
        alpha=1e-4,
        batch_size=512,
        learning_rate_init=2e-3,
        max_iter=60,
        early_stopping=True,
        n_iter_no_change=6,
        random_state=seed,
    )
    mlp.fit(Z, y)
    W1, W2 = mlp.coefs_
    b1, b2 = mlp.intercepts_
    print(f"[mlp {hidden}] {mlp.n_iter_} epochs in {time.perf_counter() - t0:.0f} s")

    prior = np.bincount(y, minlength=8) / len(y)
    logits_cal = np.maximum(Z_cal @ W1 + b1, 0) @ W2 + b2 - np.log(prior)
    p_arg = logits_cal.argmax(1)
    policy = fit_coordinate_ascent(
        logits_cal, y_cal, t_bar=float(cfg["decision"]["t_bar_us"]) * 1e-6
    )
    p_pol = policy.predict(logits_cal)
    a_arg, a_pol = per_class_recall(y_cal, p_arg), per_class_recall(y_cal, p_pol)
    fmt = lambda v: " ".join(f"{x:6.3f}" for x in v)  # noqa: E731
    print(f"calib (shift v1) argmax a_k {fmt(a_arg)}   acc {np.mean(p_arg == y_cal):.3f}")
    print(f"calib (shift v1) +bias  a_k {fmt(a_pol)}   acc {np.mean(p_pol == y_cal):.3f}")
    print(f"biases {fmt(policy.log_bias)}")

    # fold standardization into layer 1 and (bias - log prior) into layer 2
    W1f = (W1 / sd[:, None]).astype(np.float64)
    b1f = (b1 - (mu / sd) @ W1).astype(np.float64)
    b2f = (b2 - np.log(prior) + policy.log_bias).astype(np.float64)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "weights.npz", W1=W1f, b1=b1f, W2=W2.astype(np.float64), b2=b2f)
    config = {
        "model": f"v1-mlp{hidden}",
        "features": "v1",
        "n_features": N_FEATURES,
        "hidden": hidden,
        "fallback_class": fallback_class(y_cal, p_pol),
        "seed": seed,
        "train_config": str(args.config),
        "decision_log_bias": policy.log_bias.round(4).tolist(),
        "calib_shifted_acc": float(np.mean(p_pol == y_cal)),
        "calib_shifted_a_k": a_pol.round(4).tolist(),
        "calib_argmax_a_k": a_arg.round(4).tolist(),
    }
    (OUT / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (OUT / "MODEL_CARD.md").write_text(
        f"# Model card: {config['model']}\n\n"
        "- **Features:** `src/tsclf/features/v1.py` (7-sigma despike, NaN interpolation; "
        "offset- and scale-invariant per-channel stats, ACF, cross-correlations; time-reversal "
        "asymmetry and volatility clustering of ch0/ch1; no `level`, no group).\n"
        f"- **Model:** MLP 1x{hidden} ReLU (sklearn for training only), standardization folded "
        "into layer 1, logit adjustment + per-class decision biases folded into layer 2.\n"
        "- **Training data:** fit rows of our train split: clean (channel swaps undone) + "
        f"{len(cfg['train_copies'])} copies perturbed with the shift model v1 at "
        f"{', '.join(str(c['noise_factor']) for c in cfg['train_copies'])} x its noise scale.\n"
        "- **Decision biases:** coordinate ascent on the calib hold-out perturbed with the shift "
        f"model v1 ({len(cfg['decision']['shift_seeds'])} draws).\n"
        f"- **Calib (shift v1 hold-out) accuracy:** {config['calib_shifted_acc']:.3f}.\n"
        "- **Inference dependencies:** numpy, numba.\n"
        f"- **Retrain:** `uv run python scripts/train_v1.py --config {args.config}`.\n",
        encoding="utf-8",
    )
    print(f"exported {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
