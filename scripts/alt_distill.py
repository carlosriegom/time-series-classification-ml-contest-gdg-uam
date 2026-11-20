"""Experiment 20261112-alt-distill-ens: a seed ensemble of V7e's MLP distilled into the same MLP.

    uv run python scripts/alt_distill.py --config configs/alt_v7e_ref.yaml  # B0 gate, B1, B2
    uv run python scripts/alt_distill.py --config configs/alt_v7e_ref.yaml --export-arm B1

Pre-registration: ``experiments/prereg/20261112-alt-distill-ens.md`` (arms and rules fixed there).

* Teachers: ``train_v2.fit_mlp`` with the config's recipe, seeds 0-4 (exactly the dev reference
  run ``experiments/dev/alt_v7e_ref.json``; sklearn is deterministic for a seed).
* B0 (gate): mean of the teachers' uniform-prior logits on ``dev``.
* B1: ``MLPRegressor`` 1 x H on the standardised training features, target = the teachers' mean
  raw logits (h W2 + b2), centred per row; decisions use output - log(prior), as train_v2.
* B2: B1 warm-started from teacher seed 0's (unfolded) weights.
Students are folded and rounded to float32 exactly like ``fit_mlp``, so an exported student is a
drop-in artifact for V7e's generated kernel (same spec, same kernel_options, same shapes).
Results: ``experiments/dev/20261112-alt-distill-ens.json``. ``val_shifted`` / ``test_demo`` are
never read here.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import functools  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_v2  # noqa: E402

from tsclf.alt.devset import build_dev, dev_hash, dev_report  # noqa: E402
from tsclf.decision.policy import fit_coordinate_ascent  # noqa: E402
from tsclf.decision.refit import fallback_class, per_class_recall  # noqa: E402
from tsclf.features.v2 import normalize_spec, spec_hash  # noqa: E402
from tsclf.paths import EXPERIMENTS, REPO  # noqa: E402

EXP_ID = "20261112-alt-distill-ens"
TEACHER_SEEDS = (0, 1, 2, 3, 4)
STUDENT_SEEDS = (0, 1, 2)
T_BAR_US = 27.77  # V7e was exported with --no-price; decisions do not depend on it in practice
GATE = 1.015


def raw_logits(X: np.ndarray, w: dict) -> np.ndarray:
    """h W2 + b2 (sklearn's pre-softmax output) with the folded weights, float64."""
    h = np.maximum(X.astype(np.float64) @ w["W1"] + w["b1"], 0.0)
    return h @ w["W2"] + w["b2"]


def standardise(X: np.ndarray):
    """train_v2.fit_mlp's float32 standardisation: (Z, mu, sd)."""
    X = np.asarray(X, dtype=np.float32)
    mu = X.mean(0)
    sd = X.std(0) + np.float32(1e-6)
    return (X - mu) / sd, mu.astype(np.float64), sd.astype(np.float64)


def fold(coefs, intercepts, mu, sd) -> dict:
    """Same folding / float32 rounding as train_v2.fit_mlp."""
    W1, W2 = coefs
    b1, b2 = intercepts
    return {
        "W1": (W1 / sd[:, None]).astype(np.float32).astype(np.float64),
        "b1": (b1 - (mu / sd) @ W1).astype(np.float64),
        "W2": W2.astype(np.float32).astype(np.float64),
        "b2": np.asarray(b2, dtype=np.float64),
    }


def unfold(w: dict, mu, sd):
    """Folded weights -> sklearn's standardised-space coefs/intercepts (for the B2 warm start)."""
    W1 = w["W1"] * sd[:, None]
    b1 = w["b1"] + (mu / sd) @ W1
    return [W1.astype(np.float32), w["W2"].astype(np.float32)], [
        b1.astype(np.float32),
        w["b2"].astype(np.float32),
    ]


def fit_student(Z, T, mu, sd, hidden: int, seed: int, mlp_cfg: dict, init=None):
    from sklearn.neural_network import MLPRegressor

    mlp = MLPRegressor(hidden_layer_sizes=(hidden,), random_state=seed, **mlp_cfg)
    if init is not None:
        mlp.set_params(early_stopping=False)  # partial_fit refuses early stopping
        mlp.partial_fit(Z[:512], T[:512])  # allocate every internal attribute
        mlp.coefs_, mlp.intercepts_ = init
        mlp.set_params(warm_start=True, early_stopping=bool(mlp_cfg.get("early_stopping")))
    mlp.fit(Z, T)
    return fold(mlp.coefs_, mlp.intercepts_, mu, sd), mlp.n_iter_


TRAINING = {
    "B1": "sklearn MLPRegressor 1x64 ReLU fitted to the teachers' mean raw logits",
    "B2": "B1 warm-started from teacher seed 0",
    "B3": "torch MLP 1x64 ReLU, cross-entropy to the teachers' ensemble softmax, Adam + cosine",
    "B4": "torch MLP 1x64 ReLU, hard labels, Adam + cosine (control)",
    "B5": "torch MLP 1x64 ReLU, teachers' softmax on the fly, Adam + cosine, 100 epochs",
    "B6": "B5 + function matching (half of every batch = feature-space mixtures)",
}
TORCH = {"epochs": 30, "lr": 2e-3, "batch": 512, "threads": 2}  # amendment 1


def fit_torch(Z, y, P, mu, sd, hidden: int, seed: int):
    """Amendment 1 (B3 / B4): same MLP in torch, Adam + cosine decay to 0, fixed epochs.

    ``P`` = soft targets (n, 8) for B3 (cross-entropy to the ensemble's softmax), ``None`` for
    B4 (hard labels). Returns folded float32-exact weights, like ``fit_mlp``."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    torch.set_num_threads(TORCH["threads"])
    gen = torch.Generator().manual_seed(seed)
    Zt = torch.from_numpy(np.ascontiguousarray(Z, dtype=np.float32))
    yt = torch.from_numpy(np.asarray(y, dtype=np.int64))
    Pt = None if P is None else torch.from_numpy(np.ascontiguousarray(P, dtype=np.float32))
    net = torch.nn.Sequential(
        torch.nn.Linear(Zt.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 8)
    )
    opt = torch.optim.Adam(net.parameters(), lr=TORCH["lr"])
    n, bs = len(Zt), TORCH["batch"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=TORCH["epochs"] * ((n + bs - 1) // bs)
    )
    for _ in range(TORCH["epochs"]):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            out = net(Zt[idx])
            if Pt is None:
                loss = F.cross_entropy(out, yt[idx])
            else:
                loss = -(Pt[idx] * F.log_softmax(out, 1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return _fold_net(net, mu, sd), TORCH["epochs"]


def _fold_net(net, mu, sd) -> dict:
    l1, l2 = net[0], net[2]
    coefs = [l1.weight.detach().numpy().T.copy(), l2.weight.detach().numpy().T.copy()]
    intercepts = [l1.bias.detach().numpy().copy(), l2.bias.detach().numpy().copy()]
    return fold(coefs, intercepts, mu, sd)


FM_EPOCHS = 100  # amendment 2 ("patience")


def fit_fm(X, mu, sd, teachers: list, hidden: int, seed: int, mix: bool, epochs: int = FM_EPOCHS):
    """Amendment 2 (B5 / B6): the teachers label every batch on the fly (function matching).

    The K teachers (folded weights on RAW features) are one block MLP F -> 64K -> 8 whose output
    is the mean of their raw logits. ``mix``: half of each batch is replaced by mixtures
    lam x_i + (1 - lam) x_j (partner = random permutation of the batch, lam ~ U(0, 1) per row).
    The student sees (x - mu) / sd; target = softmax of the teachers' mean logits at x."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    torch.set_num_threads(TORCH["threads"])
    gen = torch.Generator().manual_seed(seed)
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    mu_t = torch.tensor(mu, dtype=torch.float32)
    isd = torch.tensor(1.0 / sd, dtype=torch.float32)
    k = len(teachers)
    tW1 = torch.tensor(np.concatenate([w["W1"] for w in teachers], 1), dtype=torch.float32)
    tb1 = torch.tensor(np.concatenate([w["b1"] for w in teachers]), dtype=torch.float32)
    tW2 = torch.tensor(np.concatenate([w["W2"] for w in teachers], 0) / k, dtype=torch.float32)
    tb2 = torch.tensor(np.mean([w["b2"] for w in teachers], 0), dtype=torch.float32)
    net = torch.nn.Sequential(
        torch.nn.Linear(Xt.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 8)
    )
    opt = torch.optim.Adam(net.parameters(), lr=TORCH["lr"])
    n, bs = len(Xt), TORCH["batch"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * ((n + bs - 1) // bs))
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, bs):
            x = Xt[perm[i : i + bs]]
            if mix:
                b = x.shape[0]
                m = b // 2
                j = torch.randperm(b, generator=gen)[:m]
                lam = torch.rand(m, 1, generator=gen)
                x = torch.cat([x[: b - m], lam * x[b - m :] + (1 - lam) * x[j]])
            with torch.no_grad():
                p = torch.softmax(torch.relu(x @ tW1 + tb1) @ tW2 + tb2, 1)
            out = net((x - mu_t) * isd)
            loss = -(p * F.log_softmax(out, 1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return _fold_net(net, mu, sd), epochs


def export(art: Path, w: dict, prior, X_dev, y_dev, rep: dict, args, cfg: dict, spec) -> None:
    """train_v2's export block, for a student (biases on all of dev, same config fields)."""
    z = raw_logits(X_dev, w) - np.log(prior)
    policy = fit_coordinate_ascent(z, y_dev, t_bar=T_BAR_US * 1e-6)
    pred = policy.predict(z)
    b2 = w["b2"] - np.log(prior) + policy.log_bias
    art.mkdir(parents=True, exist_ok=True)
    np.savez(art / "weights.npz", W1=w["W1"], b1=w["b1"], W2=w["W2"], b2=b2)
    hidden = int(w["W1"].shape[1])
    config = {
        "model": f"v2-v7e-distill-{args.export_arm.lower()}-mlp{hidden}",
        "features": spec,
        "features_hash": spec_hash(spec),
        "n_features": int(w["W1"].shape[0]),
        "hidden": hidden,
        "fallback_class": fallback_class(y_dev, pred),
        "seed": int(rep["seed"]),
        "train_config": args.config.as_posix(),
        "train_extra_val": bool(args.extra_val),
        "distill": {"experiment": EXP_ID, "arm": args.export_arm, "teachers": list(TEACHER_SEEDS)},
        "decision_log_bias": policy.log_bias.round(4).tolist(),
        "calib_shifted_acc": float(np.mean(pred == y_dev)),
        "calib_shifted_a_k": per_class_recall(y_dev, pred).round(4).tolist(),
        "dev_report_crossfit": {k: rep[k] for k in ("score_hat", "Q", "a_k", "auc")},
        "t_colab_est_us": T_BAR_US,
    }
    if cfg.get("kernel_options"):
        config["kernel_options"] = dict(cfg["kernel_options"])
    (art / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (art / "MODEL_CARD.md").write_text(
        f"# Model card: {config['model']}\n\n"
        f"- **Experiment:** `{EXP_ID}`, arm {args.export_arm}, "
        f"student seed {rep['seed']}.\n"
        "- **Features / kernel:** identical to V7e (`artifacts/current`): same specification, same "
        "kernel_options, same shapes; only the weight values differ.\n"
        f"- **Training:** {TRAINING[args.export_arm]} (teachers: V7e's MLP seeds "
        f"{list(TEACHER_SEEDS)}) on V7e's ten training copies; float32 folding as train_v2.\n"
        "- **Decision biases:** coordinate ascent on all of dev (calib rows, shift v1 seeds "
        "101-105).\n"
        f"- **dev (cross-fitted biases):** Q {rep['Q']:.4f}.\n"
        f"- **Retrain:** `uv run python scripts/alt_distill.py --config {args.config} "
        f"--export-arm {args.export_arm} --export {args.export}`.\n",
        encoding="utf-8",
    )
    print(f"exported {art}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", default=["B1", "B2"])
    ap.add_argument("--export-arm", choices=sorted(TRAINING))
    ap.add_argument("--export", type=Path, default=Path("artifacts/distill"))
    ap.add_argument("--ignore-gate", action="store_true", help="run students even if B0 fails")
    ap.add_argument("--tag", default="", help="suffix of the dev result file (parallel runs)")
    ap.add_argument(
        "--extra-val",
        action="store_true",
        help="teachers and students also train on the val rows (amendment 3; no val_shifted)",
    )
    ap.add_argument(
        "--student-seeds",
        type=int,
        nargs="+",
        default=list(STUDENT_SEEDS),
        help="re-export only: train just these seeds (the first is exported)",
    )
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    opts = dict(cfg.get("kernel_options") or {})
    train_v2.features_batch = functools.partial(train_v2.features_batch, **opts)
    spec = normalize_spec(train_v2.load_spec(cfg["features"]))
    hidden = int(cfg["hidden"])
    mlp_cfg = {**train_v2.MLP_DEFAULTS, **(cfg.get("mlp") or {})}

    t0 = time.perf_counter()
    X, y = train_v2.training_set(cfg, spec, args.extra_val)
    dev = build_dev()
    X_dev = train_v2.cached_features(
        spec, f"dev_{dev_hash()}", lambda: (dev["series"], dev["meta"]["sample_rate"])
    )
    y_dev = np.asarray(dev["labels"], dtype=np.int64)
    rid = dev["row_id"]
    print(f"features: train {X.shape}, dev {X_dev.shape} in {time.perf_counter() - t0:.0f} s")

    teachers, reps_t = [], []
    tcache = (
        train_v2.CACHE
        / f"teachers_{spec_hash(spec)[:12]}_{train_v2._key(cfg, mlp_cfg, args.extra_val)}.npz"
    )
    stored = dict(np.load(tcache)) if tcache.exists() else {}
    for seed in TEACHER_SEEDS:
        if f"W1_{seed}" in stored:  # same data, recipe and seed: fit_mlp is deterministic
            w = {k: stored[f"{k}_{seed}"] for k in ("W1", "b1", "W2", "b2")}
            prior, n_iter = stored["prior"], int(stored[f"n_iter_{seed}"])
        else:
            w, prior, n_iter = train_v2.fit_mlp(X, y, hidden, seed, mlp_cfg)
            stored.update({f"{k}_{seed}": v for k, v in w.items()})
            stored.update(prior=prior, **{f"n_iter_{seed}": n_iter})
            np.savez(tcache, **stored)
        rep = dev_report(raw_logits(X_dev, w) - np.log(prior), y_dev, rid, T_BAR_US)
        rep.update(seed=seed, epochs=int(n_iter))
        teachers.append(w)
        reps_t.append(rep)
        print(f"teacher {seed}: Q {rep['Q']:.4f} AUC 6v7 {rep['auc']['6v7']:.3f} ({n_iter} ep)")
    q_t = np.array([r["Q"] for r in reps_t])
    z_ens = np.mean([raw_logits(X_dev, w) for w in teachers], 0) - np.log(prior)
    rep_ens = dev_report(z_ens, y_dev, rid, T_BAR_US)
    ratio = rep_ens["Q"] / q_t.mean()
    print(f"B0 ensemble: Q {rep_ens['Q']:.4f} vs mean {q_t.mean():.4f} -> x{ratio:.4f}")
    result = {
        "experiment": EXP_ID,
        "config": args.config.as_posix(),
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "spec_hash": spec_hash(spec),
        "dev_hash": dev_hash(),
        "train_rows": len(y),
        "teachers": reps_t,
        "teacher_Q_mean": float(q_t.mean()),
        "teacher_Q_sd": float(q_t.std(ddof=1)),
        "B0": rep_ens,
        "B0_ratio": float(ratio),
        "gate_passed": bool(ratio >= GATE),
        "students": {},
    }
    out = (
        EXPERIMENTS
        / "dev"
        / f"{EXP_ID}_{'_'.join(args.arms)}{'_extra_val' if args.extra_val else ''}{args.tag}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    save()
    if ratio < GATE and not args.ignore_gate:
        print(f"gate failed (x{ratio:.4f} < x{GATE}): students not run")
        return 0

    Z, mu, sd = standardise(X)
    T = np.mean([raw_logits(X, w) for w in teachers], 0)
    T = (T - T.mean(1, keepdims=True)).astype(np.float32)
    best = {}
    for arm in args.arms:
        reps = []
        for seed in args.student_seeds:
            t1 = time.perf_counter()
            if arm in ("B5", "B6"):
                w, n_iter = fit_fm(X, mu, sd, teachers, hidden, seed, mix=arm == "B6")
            elif arm in ("B3", "B4"):
                P = None
                if arm == "B3":
                    P = np.exp(T - T.max(1, keepdims=True))
                    P /= P.sum(1, keepdims=True)
                w, n_iter = fit_torch(Z, y, P, mu, sd, hidden, seed)
            else:
                init = unfold(teachers[0], mu, sd) if arm == "B2" else None
                w, n_iter = fit_student(Z, T, mu, sd, hidden, seed, mlp_cfg, init)
            rep = dev_report(raw_logits(X_dev, w) - np.log(prior), y_dev, rid, T_BAR_US)
            rep.update(seed=seed, epochs=int(n_iter), fit_s=time.perf_counter() - t1)
            reps.append(rep)
            print(
                f"{arm} seed {seed}: Q {rep['Q']:.4f}  AUC 6v7 {rep['auc']['6v7']:.3f} "
                f"0v3 {rep['auc']['0v3']:.3f}  ({n_iter} ep, {rep['fit_s']:.0f} s)"
            )
            if seed == args.student_seeds[0]:
                best[arm] = (w, rep)
        q = np.array([r["Q"] for r in reps])
        thr = q_t.mean() + 2 * q_t.std(ddof=1) / np.sqrt(len(q_t))
        cand = bool(q.mean() > thr and reps[0]["Q"] > reps_t[0]["Q"])
        result["students"][arm] = {
            "runs": reps,
            "Q_mean": float(q.mean()),
            "threshold": float(thr),
            "candidate": cand,
        }
        print(f"{arm}: mean Q {q.mean():.4f} (threshold {thr:.4f}) -> candidate {cand}")
        save()
    if args.export_arm:
        w, rep = best[args.export_arm]
        art = REPO / args.export if not args.export.is_absolute() else args.export
        export(art, w, prior, X_dev, y_dev, rep, args, cfg, spec)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
