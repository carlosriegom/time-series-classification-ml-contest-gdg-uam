"""Figures of runs, the leaderboard, run comparisons and training curves.

All functions take the plain dicts/arrays the pipeline already stores (the run JSON of
``experiments/runs/<id>.json``, the predictions of ``experiments/preds/<id>.npz``) and return a
matplotlib Figure; ``save`` writes it. Colours: the validated EDA palette (one colour per class,
one per dataset); the epsilon zone uses the reserved "critical" status colour plus a text label.
These functions never pick a matplotlib backend: scripts do (``tsclf.report.runs.use_agg``).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from tsclf.eda.plots import CLASS_COLORS, INK, INK2, MUTED, SEQUENTIAL, set_style
from tsclf.metrics.score import EPS, LAM, N_CLASSES, score_hat

EVAL_COLORS = {"val": "#2a78d6", "val_shifted": "#eb6834", "test_demo": "#1baf7a"}
DATASET_ORDER = ("val", "val_shifted", "test_demo")
CRITICAL = "#d03b3b"  # status colour, always with a text label
A_FLOOR = LAM / (1 + LAM)  # without abstentions, a_k <= 0.248 puts T_k on the epsilon floor
K = N_CLASSES
PLAIN = FuncFormatter(lambda v, _: f"{v:g}")  # 100 instead of 10^2 on log axes


def _plain_log_axes(ax) -> None:
    """Log axes in plain notation: 1-2-5 ticks on short axes, powers of 10 on long ones."""
    for axis in (ax.xaxis, ax.yaxis):
        if axis.get_scale() == "log":
            lo, hi = sorted(axis.get_view_interval())
            decades = np.log10(hi / max(lo, 1e-300))
            subs = (1.0,) if decades > 2.5 else (1.0, 2.0, 5.0)
            axis.set_major_locator(LogLocator(base=10, subs=subs))
            axis.set_major_formatter(PLAIN)
            axis.set_minor_formatter(NullFormatter())


def _err(v, lo, hi) -> list[np.ndarray]:
    """Error-bar extents ``[v - lo, hi - v]`` clipped at 0.

    Rounding (a Wilson bound of 1 - 2e-16 for a perfect recall) or a point outside a percentile
    CI would give tiny negative extents, which matplotlib rejects.
    """
    v, lo, hi = (np.atleast_1d(np.asarray(x, float)) for x in (v, lo, hi))
    return [np.maximum(v - lo, 0.0), np.maximum(hi - v, 0.0)]


def save(fig, path: Path, dpi: int = 150) -> Path:
    """Write ``fig`` as PNG (creating the folder) and close it.

    150 dpi keeps 7-pt annotations legible on HiDPI screens (100 dpi looked soft).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def wilson(c, n, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """Wilson score interval of a binomial proportion ``c / n`` (well behaved near 0 and 1)."""
    c, n = np.asarray(c, float), np.maximum(np.asarray(n, float), 1)
    p = c / n
    d = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    lo = np.where(c <= 0, 0.0, np.clip(centre - half, 0.0, 1.0))  # exact ends: rounding would
    hi = np.where(c >= n, 1.0, np.clip(centre + half, 0.0, 1.0))  # leave 1 - 2e-16 for c = n
    return lo, hi


def _counts(d: dict) -> tuple[np.ndarray, np.ndarray]:
    cm = np.asarray(d["confusion"], float)
    return np.diag(cm[:, :K]), cm.sum(1)


# ------------------------------------------------------------------------------- run summary


def _recall_panel(ax, datasets: dict) -> None:
    names = [n for n in DATASET_ORDER if n in datasets]
    width = 0.8 / len(names)
    x = np.arange(K)
    ax.axhspan(0, A_FLOOR, color=CRITICAL, alpha=0.08, lw=0)
    for i, name in enumerate(names):
        c, n = _counts(datasets[name])
        a = c / np.maximum(n, 1)
        lo, hi = wilson(c, n)
        xs = x + (i - (len(names) - 1) / 2) * width
        ax.bar(xs, a, width * 0.9, color=EVAL_COLORS[name], label=f"{name} (n={int(n.sum())})")
        ax.errorbar(
            xs, a, yerr=_err(a, lo, hi), fmt="none", ecolor=INK2, elinewidth=0.8, capsize=1.5
        )
    ax.set(
        ylim=(0, 1.3),
        xticks=x,
        xlabel="class",
        ylabel="recall a_k",
        title="Recall per class (95 % Wilson CI)",
    )
    ax.set_yticks(np.linspace(0, 1, 6))
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(color=CRITICAL, alpha=0.15, lw=0))
    labels.append(f"ε zone (a ≤ {A_FLOOR:.2f}): T_k on the floor if no abstentions")
    ax.legend(handles, labels, loc="upper center", ncol=2, fontsize=7)


def _terms_panel(ax, d: dict, score: float) -> None:
    T = np.asarray(d["T_k"], float)
    logT = np.log10(T)
    kmin = int(np.argmin(T))
    edges = [INK if k == kmin else "none" for k in range(K)]
    ax.bar(np.arange(K), logT, 0.7, color=CLASS_COLORS, edgecolor=edges, linewidth=2)
    ax.axhline(
        np.log10(score), color=INK, lw=1.2, ls="--", label=f"Score (geo. mean) = {score:.1f}"
    )
    ax.axhline(np.log10(EPS), color=CRITICAL, lw=1.0, label="ε floor (T_k = 0.01)")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor="none", edgecolor=INK, linewidth=2))
    labels.append(f"weakest: class {kmin} (T = {T[kmin]:.3g})")
    ax.set(
        xticks=np.arange(K),
        xlabel="class",
        ylabel="log10 T_k",
        ylim=(min(np.log10(EPS), logT.min()) - 0.4, logT.max() + 1.3),
        title="Class terms T_k (val_shifted): below the line drags the Score",
    )
    ax.legend(handles, labels, fontsize=7, loc="upper center", ncol=2)


def _confusion_panel(ax, d: dict, title: str) -> None:
    cm = np.asarray(d["confusion"], float)
    rows = cm[:, :K] / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(rows, cmap=SEQUENTIAL, vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(rows):
        if v >= 0.005:
            ax.text(
                j,
                i,
                f"{100 * v:.0f}",
                ha="center",
                va="center",
                fontsize=7,
                color="#ffffff" if v > 0.55 else INK,
            )
    ax.set(xticks=range(K), yticks=range(K), xlabel="predicted", ylabel="true", title=title)
    ax.grid(False)
    extra = cm[:, K:].sum(0)
    if extra.sum():
        ax.set_xlabel(f"predicted   (abstain {int(extra[0])}, failed {int(extra[1])})")


def _latency_lines(m: dict, lat: dict) -> list[str]:
    lines = []
    if m.get("latency_colab_us") is not None:
        lines.append(f"Colab harness estimate: {m['latency_colab_us']:.1f} µs")
    if m.get("latency_colab_us_additive") is not None:
        lines.append(f"(additive reading: {m['latency_colab_us_additive']:.1f} µs)")
    if m.get("colab_factor") is not None:
        flag = "" if m.get("colab_factor_calibrated", True) else " UNCALIBRATED"
        lines.append(
            f"f_Colab {m['colab_factor']:.2f}{flag} · r_harness {m.get('harness_ratio', 1):.2f}"
        )
    if m.get("recalibrated"):
        lines.append(
            f"recalibrated now (registered: {m.get('registered_latency_colab_us', 0):.1f} µs)"
        )
    if lat.get("load_warning"):
        lines.append(f"WARNING: benched under system load {lat.get('load_avg_1m') or 0:.1f}")
    return lines


def _latency_panel(ax, m: dict) -> None:
    lat = m.get("latency_local_us") or {}
    edges, counts = lat.get("hist_edges_us"), lat.get("hist_counts")
    if edges and counts:
        frac = np.asarray(counts, float) / max(sum(counts), 1)
        ax.stairs(frac, edges, fill=True, color=MUTED, alpha=0.45, label="calls")
        ax.set_xscale("log")
        _plain_log_axes(ax)
    else:
        ax.set_yticks([])
        ax.text(
            0.5,
            0.5,
            "per-call histogram not stored for this run\n(re-evaluate it to get one)",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=8,
            color=MUTED,
        )
    for key, ls in (("mean_us", "-"), ("p50_us", "--"), ("p99_us", ":")):
        if lat.get(key) is not None:
            ax.axvline(lat[key], color=INK, ls=ls, lw=1.2, label=f"{key[:-3]} {lat[key]:.2f} µs")
    ax.text(
        0.98,
        0.97,
        "\n".join(_latency_lines(m, lat)),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7,
        color=INK2,
    )
    ax.set(
        xlabel="predict latency, local bench (µs)",
        ylabel="fraction of calls",
        title=f"Latency on {m.get('machine', 'this machine')}",
    )
    ax.legend(fontsize=7, loc="center right")


def _tradeoff_panel(ax, m: dict, others: list[dict]) -> None:
    d = m["datasets"]["val_shifted"]
    a, e = np.asarray(d["a_k"], float), np.asarray(d["e_k"], float)
    n_max = float(m.get("n_max") or 1e7)
    t = np.geomspace(1e-6, 1e-2, 200)
    ax.plot(
        t * 1e6,
        score_hat(a, e, t, n_max),
        color=EVAL_COLORS["val_shifted"],
        label="same accuracy, other latencies",
    )
    t_sol = 60.0 / n_max * 1e6
    ax.axvspan(1.0, t_sol, color=MUTED, alpha=0.15, lw=0, label=f"no gain below {t_sol:.0f} µs")
    for r in others:
        rm = r["metrics"]
        if rm.get("latency_colab_us") is None:
            continue
        ax.plot(rm["latency_colab_us"], rm["score_hat"], "o", ms=5, color=MUTED)
        ax.annotate(
            r["id"],
            (rm["latency_colab_us"], rm["score_hat"]),
            xytext=(4, -9),
            textcoords="offset points",
            fontsize=6,
            color=INK2,
        )
    s, tc = m["score_hat"], m.get("latency_colab_us")
    if tc is not None:
        lo, hi = m.get("score_hat_ci") or (s, s)
        ax.errorbar(
            [tc],
            [s],
            yerr=_err(s, lo, hi),
            fmt="o",
            ms=6,
            color=INK,
            capsize=2,
            label=f"this run: {s:.1f} [{lo:.0f}, {hi:.0f}]",
        )
    if m.get("latency_colab_us_additive") and m.get("score_hat_harness_additive"):
        ax.plot(
            m["latency_colab_us_additive"],
            m["score_hat_harness_additive"],
            "o",
            ms=6,
            mfc="none",
            mec=INK,
            label="additive latency reading",
        )
    ax.set(
        xscale="log",
        yscale="log",
        xlim=(1, 1e4),
        xlabel="mean predict latency in Colab (µs)",
        ylabel="score_hat",
        title="Expected Score vs latency (val_shifted accuracy)",
    )
    _plain_log_axes(ax)
    ax.legend(fontsize=7, loc="lower left")


def _header(r: dict) -> str:
    m = r["metrics"]
    ds = m.get("datasets", {})
    accs = " / ".join(f"{n} {ds[n]['accuracy']:.3f}" for n in DATASET_ORDER if n in ds)
    lo, hi = m.get("score_hat_ci") or [np.nan, np.nan]
    lat = (m.get("latency_local_us") or {}).get("mean_us", np.nan)
    sha = r.get("git_sha", "")[:7] + ("+dirty" if r.get("git_dirty") else "")
    line1 = (
        f"{r['id']}  ·  decision: {r.get('decision', 'pending')}  ·  sha {sha}  ·  "
        f"{m.get('machine', '?')}  ·  {r.get('date', '')}"
    )
    colab = m.get("latency_colab_us")
    line2 = (
        f"score_hat {m['score_hat']:.1f} [{lo:.1f}, {hi:.1f}]   accuracy {accs}   "
        f"min a_k {m.get('min_class_acc', np.nan):.3f}   t̄ local {lat:.2f} µs → Colab "
        f"{colab if colab is not None else np.nan:.1f} µs   setup {m.get('setup_s', np.nan):.1f} s"
    )
    return line1 + "\n" + line2


def run_summary(record: dict, others: list[dict] | None = None):
    """One-page summary of a registered run (the dict of ``experiments/runs/<id>.json``).

    Panels: recall per class and dataset (Wilson CI) with the epsilon zone; class terms T_k on
    val_shifted (which class drags the geometric mean); expected Score vs latency (where the run
    sits, what speed would buy, other comparable runs); confusion matrices (val_shifted and
    test_demo, or val); latency distribution of the local bench with the Colab estimate.
    """
    set_style()
    m = record["metrics"]
    ds = m["datasets"]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.2), layout="constrained")
    _recall_panel(axes[0, 0], ds)
    _terms_panel(axes[0, 1], ds["val_shifted"], m["score_hat"])
    _tradeoff_panel(axes[0, 2], m, others or [])
    _confusion_panel(axes[1, 0], ds["val_shifted"], "Confusion, val_shifted (% of each true class)")
    second = "test_demo" if "test_demo" in ds else "val"
    note = " (sanity only, n=400)" if second == "test_demo" else ""
    _confusion_panel(axes[1, 1], ds[second], f"Confusion, {second}{note}")
    _latency_panel(axes[1, 2], m)
    fig.suptitle(_header(record), fontsize=10, color=INK, x=0.01, ha="left")
    return fig


# ------------------------------------------------------------------------------- leaderboard


def _comparability(r: dict, ref: dict) -> str:
    """'' if ``r`` can be compared with ``ref`` (same val_shifted AND machine), else why not."""
    m, mr = r["metrics"], ref["metrics"]
    vs = (m.get("data_versions") or {}).get("val_shifted.npz")
    if vs != (mr.get("data_versions") or {}).get("val_shifted.npz"):
        return "other val_shifted"
    if m.get("machine") != mr.get("machine"):
        return "other machine"
    return ""


def leaderboard(runs: list[dict]):
    """Overview of every scored run: Score vs Colab latency, and recall per class.

    A run is comparable with the newest one only if it was evaluated on the same val_shifted
    (content hash) AND benched on the same machine (as ``scripts/compare.py`` requires); the
    others are drawn in grey with the reason.
    """
    set_style()
    scored = [
        r
        for r in runs
        if (r.get("metrics") or {}).get("score_hat") is not None
        and (r.get("metrics") or {}).get("latency_colab_us") is not None
    ]
    scored.sort(key=lambda r: r["metrics"]["score_hat"], reverse=True)
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16, max(4.0, 1.2 + 0.45 * len(scored))),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.3]},
    )
    if not scored:
        return fig
    newest = max(scored, key=lambda r: r.get("date", ""))
    why = {r["id"]: _comparability(r, newest) for r in scored}
    ax = axes[0]
    for r in scored:
        m = r["metrics"]
        lo, hi = m.get("score_hat_ci") or [m["score_hat"]] * 2
        col = MUTED if why[r["id"]] else INK
        ax.errorbar(
            m["latency_colab_us"],
            m["score_hat"],
            yerr=_err(m["score_hat"], lo, hi),
            fmt="o",
            ms=6,
            color=col,
            capsize=2,
        )
        ax.annotate(
            r["id"] + (f" ({why[r['id']]})" if why[r["id"]] else ""),
            (m["latency_colab_us"], m["score_hat"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=7,
            color=col,
        )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="mean predict latency in Colab (µs)",
        ylabel="score_hat [CI95]",
        title="Runs: expected Score vs latency",
    )
    _plain_log_axes(ax)

    A = np.array([r["metrics"].get("a_k") or [np.nan] * K for r in scored], float)
    ax = axes[1]
    ax.imshow(A, cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(A):
        if np.isfinite(v):
            mark = " ε" if v <= A_FLOOR else ""
            ax.text(
                j,
                i,
                f"{v:.2f}{mark}",
                ha="center",
                va="center",
                fontsize=7,
                color="#ffffff" if v > 0.55 else INK,
            )
    ax.set_xticks(range(K), [str(k) for k in range(K)])
    ax.set_yticks(range(len(scored)), [r["id"] + (" *" if why[r["id"]] else "") for r in scored])
    ax.set(
        xlabel="class",
        title="Recall a_k on val_shifted (* = other val_shifted or machine: not comparable)",
    )
    ax.grid(False)
    return fig


# ------------------------------------------------------------------------------- comparison


def per_class_delta(y, pred_a, pred_b, n_boot: int = 2000, seed: int = 0):
    """Recall difference B - A per class with a paired bootstrap CI95 (rows resampled in class)."""
    rng = np.random.default_rng(seed)
    y, pa, pb = (np.asarray(v) for v in (y, pred_a, pred_b))
    out = np.zeros((K, 3))
    for k in range(K):
        idx = np.flatnonzero(y == k)
        if not len(idx):
            out[k] = np.nan
            continue
        d = (pb[idx] == k).astype(float) - (pa[idx] == k).astype(float)
        boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
        out[k] = d.mean(), *np.quantile(boots, [0.025, 0.975])
    return out


def comparison(name_a: str, name_b: str, y, pred_a, pred_b, result: dict | None = None):
    """Paired comparison of two runs: per-class recall change and Δscore_hat per N_max scenario."""
    set_style()
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 4.2), layout="constrained", gridspec_kw={"width_ratios": [1.6, 1]}
    )
    d = per_class_delta(y, pred_a, pred_b)
    ax = axes[0]
    ax.axhline(0, color=MUTED, lw=1)
    ax.bar(np.arange(K), d[:, 0], 0.6, color=CLASS_COLORS)
    ax.errorbar(
        np.arange(K),
        d[:, 0],
        yerr=_err(d[:, 0], d[:, 1], d[:, 2]),
        fmt="none",
        ecolor=INK,
        capsize=2,
    )
    ax.set(
        xticks=np.arange(K),
        xlabel="class",
        ylabel="recall change (B - A)",
        title="Per-class recall change (paired bootstrap CI95)",
    )
    ax = axes[1]
    if result and result.get("scenarios"):
        sc = result["scenarios"]
        names = list(sc)
        vals = np.array([[sc[n]["delta"], sc[n]["ci_low"], sc[n]["ci_high"]] for n in names])
        ax.axvline(0, color=MUTED, lw=1)
        ax.errorbar(
            vals[:, 0],
            np.arange(len(names)),
            xerr=_err(vals[:, 0], vals[:, 1], vals[:, 2]),
            fmt="o",
            color=INK,
            capsize=3,
        )
        ax.set_yticks(range(len(names)), names)
        ax.set(xlabel="Δ score_hat (B - A)", title=f"Verdict: {result.get('verdict', '?')}")
    else:
        ax.axis("off")
    fig.suptitle(f"{name_b} vs {name_a}", x=0.01, ha="left")
    return fig


# ------------------------------------------------------------------------------- training


def training(loss_curve, val_scores=None, a_before=None, a_after=None, title: str = ""):
    """Training curves (loss and internal-validation accuracy per epoch) and the effect of the
    decision biases on the recall per class of the calibration hold-out.

    The biases are fitted on that same hold-out, so the "after" bars are in-sample (optimistic);
    the out-of-sample effect is what ``scripts/evaluate.py`` measures on val_shifted.
    """
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.0), layout="constrained")
    ax = axes[0]
    ax.plot(np.arange(1, len(loss_curve) + 1), loss_curve, color=INK, label="training loss")
    ax.set(xlabel="epoch", ylabel="loss", title="Training curve")
    if val_scores is not None and len(val_scores):
        ax2 = ax.inset_axes([0.55, 0.45, 0.42, 0.45])
        ax2.plot(np.arange(1, len(val_scores) + 1), val_scores, color=EVAL_COLORS["val"])
        ax2.set_title("internal validation accuracy", fontsize=7)
        ax2.tick_params(labelsize=6)
    ax.legend(fontsize=7, loc="upper left")
    ax = axes[1]
    if a_before is not None and a_after is not None:
        x = np.arange(K)
        ax.axhspan(0, A_FLOOR, color=CRITICAL, alpha=0.08, lw=0)
        ax.bar(x - 0.2, a_before, 0.4, color=MUTED, label="argmax (prior removed)")
        ax.bar(
            x + 0.2,
            a_after,
            0.4,
            color=EVAL_COLORS["val_shifted"],
            label="with decision biases (in-sample)",
        )
        ax.set(
            ylim=(0, 1.15),
            xticks=x,
            xlabel="class",
            ylabel="recall a_k",
            title="Calibration hold-out: decision biases (fitted on these rows)",
        )
        ax.legend(fontsize=7, loc="upper center", ncol=2)
    else:
        ax.axis("off")
    if title:
        fig.suptitle(title, x=0.01, ha="left")
    return fig
