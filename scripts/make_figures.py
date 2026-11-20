"""Draw the figures of README.md into docs/figures/.

    uv run python scripts/make_figures.py         # results figures (PNG) from the repo's records
    uv run python scripts/make_figures.py --eda   # + the EDA figures (SVG) of the executed notebook

Sources: experiments/runs/*.json read through the current latency calibration, exactly as
experiments/leaderboard.md (``tsclf.report.runs.current_estimate``); experiments/speed_of_light.json
(the wall-clock cap on the number of scored samples); the Score formula of ``tsclf.metrics.score``;
the same-session Colab A/B latency ratios recorded in experiments/prereg/ (``LATENCY_GAINS``, each
with its source); the official result shown by the organizers (``OFFICIAL_*``, README §7).
``--eda`` copies the SVG output of the cells tagged ``fig-*`` in
notebooks/01_eda_data_and_shift.ipynb (run ``make eda`` first to refresh them).
"""

from __future__ import annotations

import argparse
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tsclf.eda.plots import INK, INK2, MUTED, SURFACE, set_style
from tsclf.evaluation import n_max
from tsclf.metrics.score import EPS, LAM, score_hat
from tsclf.paths import REPO
from tsclf.registry import load_runs
from tsclf.report.runs import current_estimate

OUT = REPO / "docs" / "figures"
NOTEBOOK = REPO / "notebooks" / "01_eda_data_and_shift.ipynb"
# notebook cells (tag fig-<name>) whose figure README.md shows, exported as eda_<name>.svg
EDA_FIGURES = (
    "examples",
    "channel-roles",
    "time-arrow",
    "shortcut-level",
    "shortcut-ch3",
    "shortcut-swaps",
)
# run record of the delivered model (B5 + fast_repair + lean predict)
DELIVERED = "20261112-b5frlean-mac"
BLUE, ORANGE = "#2a78d6", "#eb6834"  # categorical slots 1-2 of the validated palette
DPI = 150
# official result of the delivered model (mean of 3 runs), shown by the organizers at the award
# session (README §7): latency per sample (µs), Score, Score once the wall-clock cap was lifted
OFFICIAL_LATENCY_US, OFFICIAL_SCORE, OFFICIAL_SCORE_NO_CAP = 31.0, 203.9, 269.0

# (label, run id, kind): the adopted milestones, in the order they were adopted
MILESTONES = [
    ("Official baseline (generic features + GBM)", "20261101-official-baseline", "reference"),
    ("v0: numba features + MLP", "20261105-v0-mlp-features", "reference"),
    ("+ score-optimal decision biases", "20261110-decision-bias-v1", "quality"),
    ("v1: shortcut-free features, time asymmetry", "20261110-features-v1", "quality"),
    ("Lean predict path (1 call, 3 arguments)", "20261110-latency-wrapper", "latency"),
    ("Faster kernel (cleaning, float32 weights)", "20261110-latency-kernel", "latency"),
    ("E1: drop ch2/ch3 shape statistics", "20261111-v2-economy", "latency"),
    ("M4: + 4 MiniRocket columns", "20261111-v2-minirocket-b", "quality"),
    ("V5: volatility clustering", "20261111-v2-volclust", "quality"),
    ("V6: common source s01 + envelope", "20261111-v6-source", "quality"),
    ("V7: third-order cumulants + envelope ACF", "20261111-v7-c3", "quality"),
    ("V7r: ten shifted training copies", "20261111-v7-r2", "quality"),
    ("V7e: drop 20 redundant columns", "20261111-v7r-economy", "latency"),
    ("B5: distilled from a 5-seed ensemble", "20261112-b5-mac", "quality"),
    ("+ fast_repair (cleaning skips clean blocks)", "20261112-b5fr-mac", "latency"),
    ("+ lean predict (no Python checks)", "20261112-b5frlean-mac", "latency"),
]
KIND_COLOR = {"quality": BLUE, "latency": ORANGE, "reference": MUTED}
KIND_LABEL = {
    "quality": "quality change",
    "latency": "latency change",
    "reference": "baseline and first model",
}

# (label, latency ratio new / old in the Colab harness, source prereg): ratio of the mean harness
# latencies (first two) or mean of the per-round ratios of a same-session A/B (3-5 rounds, rotated
# order). Intel Xeon unless the label says AMD; E1 and V7e also changed the quality slightly.
LATENCY_GAINS = [
    ("Lean predict path (v1)", 30.6 / 50.1, "20261110-latency-wrapper"),
    ("Faster kernel (v1)", 27.8 / 30.6, "20261110-latency-kernel"),
    ("E1: drop ch2/ch3 shape statistics", 0.911, "20261111-v2-economy"),
    ("fast_fill: cleaning compiled once", 0.910, "20261111-cold-latency"),
    ("chan_loops + fuse_more: less machine code", 0.952, "20261111-v7-cold"),
    ("V7e: drop 20 redundant columns", 0.933, "20261111-v7r-economy"),
    ("fast_repair (Intel)", 0.934, "20261112-fast-repair"),
    ("fast_repair (AMD)", 0.894, "20261112-fast-repair"),
    ("Lean predict, no Python checks", 0.910, "20261112-lean-predict"),
]


def _runs() -> dict[str, dict]:
    return {r["id"]: current_estimate(r)["metrics"] for r in load_runs()}


def _save(fig, name: str) -> None:
    path = OUT / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.relative_to(REPO)}")


def score_vs_latency(runs: dict[str, dict]) -> None:
    """Expected Score of the delivered model's per-class rates as a function of latency.

    The curve is ``score_hat`` (``val_shifted`` rates, our measured wall-clock cap); the orange
    markers are the official result, with and without the official runs' wall-clock cap.
    """
    d = runs[DELIVERED]["datasets"]["val_shifted"]
    a, e = np.asarray(d["a_k"]), np.asarray(d["e_k"])
    cap = n_max()
    t_us = np.geomspace(5, 200, 300)
    capped = np.array([score_hat(a, e, t * 1e-6, cap) for t in t_us])
    free = np.array([score_hat(a, e, t * 1e-6, np.inf) for t in t_us])
    t_cap = 60.0 / cap * 1e6

    fig, ax = plt.subplots(figsize=(6.6, 3.5), layout="constrained")
    ax.axvspan(t_us[0], t_cap, color="#f0efec", lw=0)
    ax.text(
        t_cap * 0.93,
        60,
        "30-min wall-clock cap\nbinds in our runs",
        ha="right",
        color=INK2,
        fontsize=8,
    )
    ax.plot(t_us, free, color=MUTED, lw=1.2, ls=(0, (4, 3)), label="without the wall-clock cap")
    ax.plot(t_us, capped, color=BLUE, lw=2, label="score_hat: delivered model's quality Q")
    for t, note in ((50.1, "50 µs"), (20.9, "21 µs (Intel)"), (14.7, "14.7 µs (AMD)")):
        s = score_hat(a, e, t * 1e-6, cap)
        ax.plot(t, s, "o", ms=7, color=BLUE, mec="white", mew=2, zorder=3)
        ax.annotate(
            f"{s:.0f} at {note}", (t, s), xytext=(8, 6), textcoords="offset points", color=INK
        )
    # official result: filled = cap lifted (full 60 s of predict time), open = with the cap
    t_off = OFFICIAL_LATENCY_US
    ax.plot(t_off, OFFICIAL_SCORE_NO_CAP, "o", ms=7, color=ORANGE, mec="white", mew=2, zorder=4)
    ax.plot(t_off, OFFICIAL_SCORE, "o", ms=7, mfc=SURFACE, mec=ORANGE, mew=2, zorder=4)
    ax.plot([], [], "o", ms=7, color=ORANGE, mec="white", mew=2, label="official, mean of 3 runs")
    for s, note in (
        (OFFICIAL_SCORE_NO_CAP, f"official {OFFICIAL_SCORE_NO_CAP:.0f} at {t_off:.0f} µs"),
        (OFFICIAL_SCORE, f"official {OFFICIAL_SCORE:.0f}, wall-clock cap"),
    ):
        ax.annotate(
            note,
            (t_off, s),
            xytext=(-9, -2),
            textcoords="offset points",
            ha="right",
            va="top",
            color=INK,
        )
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 20, 50, 100, 200], ["5", "10", "20", "50", "100", "200"])
    ax.set_xlim(t_us[0], t_us[-1])
    ax.set_ylim(0, None)
    ax.set_xlabel("mean latency of predict in the Colab harness (µs, log scale)")
    ax.set_ylabel("Score")
    ax.set_title("Same model, different speed: Score ∝ 1/√latency until the clock cap", loc="left")
    ax.legend(loc="upper right")
    _save(fig, "score_vs_latency.png")


def epsilon_cliff() -> None:
    """Score multiplier when one class's recall moves and the other seven stay at 0.8."""
    a = np.linspace(0.01, 1.0, 600)
    n_k = n_max() / 8

    def term(x):
        return np.maximum(EPS, np.sqrt(n_k) * (x - LAM * (1 - x)) * x**2)

    mult = (term(a) / term(0.8)) ** (1 / 8)
    thr = LAM / (1 + LAM)
    floor = (EPS / term(0.8)) ** (1 / 8)

    fig, ax = plt.subplots(figsize=(6.6, 3.2), layout="constrained")
    ax.plot(a, mult, color=BLUE, lw=2)
    ax.axvline(thr, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.annotate(
        f"recall < λ/(1+λ) ≈ {thr:.3f}: the class term falls to ε = {EPS}\n"
        f"and the whole Score is multiplied by ≈ {floor:.2f}",
        (thr, floor),
        xytext=(14, 4),
        textcoords="offset points",
        color=INK,
        fontsize=8,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("recall of one class (the other seven at 0.8, no abstention)")
    ax.set_ylabel("Score relative to all classes at 0.8")
    ax.set_title("One weak class drags down the whole geometric mean", loc="left")
    _save(fig, "epsilon_cliff.png")


def progression(runs: dict[str, dict]) -> None:
    """score_hat of every adopted milestone, same val_shifted, same latency calibration."""
    labels = [m[0] for m in MILESTONES]
    vals = [runs[m[1]]["score_hat"] for m in MILESTONES]
    kinds = [m[2] for m in MILESTONES]
    y = np.arange(len(MILESTONES))[::-1]

    fig, ax = plt.subplots(figsize=(7.2, 5.2), layout="constrained")
    ax.barh(y, vals, height=0.62, color=[KIND_COLOR[k] for k in kinds], edgecolor="none")
    for yi, v in zip(y, vals, strict=True):
        ax.text(v + 4, yi, f"{v:.2f}" if v < 1 else f"{v:.0f}", va="center", color=INK, fontsize=8)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(vals) * 1.1)
    ax.set_xlabel("score_hat: our estimate of the Score (val_shifted, Colab latency)")
    ax.set_title("From 0.35 to 340: every adopted change", loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=KIND_COLOR[k]) for k in KIND_LABEL]
    ax.legend(handles, KIND_LABEL.values(), loc="upper right")
    _save(fig, "progression.png")


def recall_per_class(runs: dict[str, dict]) -> None:
    """Per-class recall of the delivered model on val_shifted and test_demo (with CI95)."""
    ds = runs[DELIVERED]["datasets"]
    a_vs = np.asarray(ds["val_shifted"]["a_k"])
    a_td = np.asarray(ds["test_demo"]["a_k"])
    n_td = 50  # test_demo has 50 samples per class
    z = 1.96  # Wilson interval
    centre = (a_td + z**2 / (2 * n_td)) / (1 + z**2 / n_td)
    half = z * np.sqrt(a_td * (1 - a_td) / n_td + z**2 / (4 * n_td**2)) / (1 + z**2 / n_td)
    k = np.arange(8)

    fig, ax = plt.subplots(figsize=(6.6, 3.2), layout="constrained")
    ax.bar(k, a_vs, width=0.6, color=BLUE, label="val_shifted (20 006 samples)")
    ax.errorbar(
        k,
        a_td,
        yerr=[a_td - (centre - half), centre + half - a_td],
        fmt="o",
        ms=7,
        color=ORANGE,
        mec="white",
        mew=2,
        ecolor=ORANGE,
        elinewidth=1.2,
        capsize=0,
        label="test_demo (50 per class, CI95)",
    )
    thr = LAM / (1 + LAM)
    ax.axhline(thr, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(7.45, thr + 0.02, "ε cliff", ha="right", color=INK2, fontsize=8)
    for ki, v in zip(k, a_vs, strict=True):
        ax.text(ki, 0.04, f"{v:.2f}", ha="center", color="white", fontsize=8, fontweight="bold")
    ax.set_xticks(k)
    ax.set_xlabel("class")
    ax.set_ylabel("recall a_k")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="x", visible=False)
    ax.set_title("Delivered model: recall per class (6 and 7 are the hard pair)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    _save(fig, "recall_per_class.png")


def latency_gains() -> None:
    """Same-session Colab A/B ratios of every adopted latency change."""
    labels = [g[0] for g in LATENCY_GAINS]
    ratios = np.array([g[1] for g in LATENCY_GAINS])
    y = np.arange(len(LATENCY_GAINS))[::-1]

    fig, ax = plt.subplots(figsize=(6.6, 3.6), layout="constrained")
    ax.barh(y, 1 - ratios, height=0.62, color=ORANGE, edgecolor="none")
    for yi, r in zip(y, ratios, strict=True):
        ax.text(1 - r + 0.008, yi, f"×{r:.3f}", va="center", color=INK, fontsize=8)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 0.45)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4], ["0 %", "−10 %", "−20 %", "−30 %", "−40 %"])
    ax.set_xlabel("latency reduction in the Colab harness (same-session A/B, rotated order)")
    ax.set_title("Latency changes, each measured where it is scored", loc="left")
    _save(fig, "latency_gains.png")


def eda_figures() -> None:
    """Copy the SVG output of the EDA notebook cells tagged ``fig-<name>`` to eda_<name>.svg."""
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    n = 0
    for cell in nb["cells"]:
        tags = [
            t
            for t in cell.get("metadata", {}).get("tags", [])
            if t.removeprefix("fig-") in EDA_FIGURES
        ]
        if not tags:
            continue
        outputs = cell.get("outputs", [])
        svgs = [o["data"]["image/svg+xml"] for o in outputs if "image/svg+xml" in o.get("data", {})]
        if len(svgs) != 1:
            raise SystemExit(f"cell tagged {tags[0]} has {len(svgs)} SVG outputs (expected 1)")
        svg = svgs[0] if isinstance(svgs[0], str) else "".join(svgs[0])
        path = OUT / f"eda_{tags[0].removeprefix('fig-').replace('-', '_')}.svg"
        path.write_text(svg, encoding="utf-8")
        print(f"wrote {path.relative_to(REPO)}")
        n += 1
    if n != len(EDA_FIGURES):
        raise SystemExit(f"found {n} of the {len(EDA_FIGURES)} tagged figures in the EDA notebook")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--eda", action="store_true", help="also export the EDA notebook figures")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    set_style()
    runs = _runs()
    score_vs_latency(runs)
    epsilon_cliff()
    progression(runs)
    recall_per_class(runs)
    latency_gains()
    if args.eda:
        eda_figures()
    return 0


if __name__ == "__main__":
    sys.exit(main())
