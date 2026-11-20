"""Plotting helpers and the colour palette of the EDA notebook.

Palette (validated with the dataviz validator, light surface): the 8 categorical slots in
fixed order give one colour per class (adjacent-pair CVD dE >= 9.1); the first three slots
(validated all-pairs) give one colour per dataset. Diverging maps go blue - grey - red with
the grey at the neutral value; sequential maps are a single blue ramp.
"""

from __future__ import annotations

import re

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

CLASS_COLORS = [
    "#2a78d6",  # 0 blue
    "#eb6834",  # 1 orange
    "#1baf7a",  # 2 aqua
    "#eda100",  # 3 yellow
    "#e87ba4",  # 4 magenta
    "#008300",  # 5 green
    "#6250d6",  # 6 violet
    "#e34948",  # 7 red
]
SET_COLORS = {"train": "#2a78d6", "val_shifted": "#eb6834", "test_demo": "#1baf7a"}
EXAMPLE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
DIVERGING = LinearSegmentedColormap.from_list("eda_div", ["#2a78d6", "#f0efec", "#e34948"])
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "eda_seq", ["#cde2fb", "#86b6ef", "#2a78d6", "#1c5cab", "#0d366b"]
)


def set_style() -> None:
    """Recessive axes and grid, thin lines, legends without frame."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "figure.dpi": 80,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.labelcolor": INK2,
            "axes.edgecolor": AXIS,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK2,
            "ytick.labelcolor": INK2,
            "lines.linewidth": 1.6,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "axes.prop_cycle": mpl.cycler(color=CLASS_COLORS),
        }
    )


_BASE64 = re.compile(r"(data:image/[\w.+-]+;base64,)([A-Za-z0-9+/=\s]*)")


def _one_line_svg(svg):
    """Same SVG without line breaks: whitespace removed inside embedded base64 images (which
    matplotlib wraps at 76 characters) and newlines turned into spaces elsewhere (they only
    separate tags and path commands).

    The notebook JSON stores multi-line outputs one line per string, with indentation and
    quotes: for matplotlib's many short SVG lines that is ~30 % of the file.
    """
    if not isinstance(svg, str):
        return svg
    svg = _BASE64.sub(lambda m: m.group(1) + re.sub(r"\s+", "", m.group(2)), svg)
    return svg.replace("\n", " ")


def setup_notebook(fmt: str = "svg") -> None:
    """``set_style()`` plus vector inline figures for notebooks.

    The default inline PNG (72-80 dpi) is upscaled by HiDPI screens and its text looks blurry;
    SVG stays sharp at any zoom. Each SVG is stored on one line (``_one_line_svg``) to keep the
    notebook small, and is deterministic (fixed id salt, no date) so re-running an unchanged
    notebook does not rewrite its figures. Dense scatter clouds should pass ``rasterized=True``:
    rasterized parts are drawn at ``figure.dpi``. Outside an IPython kernel only the style is
    set.
    """
    set_style()
    mpl.rcParams["figure.dpi"] = 110
    mpl.rcParams["svg.hashsalt"] = "tsclf-eda"
    try:
        from IPython import get_ipython
    except ImportError:
        return
    ip = get_ipython()
    if ip is None:  # plain Python: do not create an IPython shell as a side effect
        return
    from matplotlib.figure import Figure
    from matplotlib_inline.backend_inline import set_matplotlib_formats

    set_matplotlib_formats(fmt, metadata={"Date": None})
    if fmt == "svg":
        svg = ip.display_formatter.formatters["image/svg+xml"]
        draw = svg.lookup_by_type(Figure)
        svg.for_type(Figure, lambda fig: _one_line_svg(draw(fig)))


def grid(nrows: int, ncols: int, w: float = 3.6, h: float = 2.6, **kw):
    """``plt.subplots`` sized per panel; always returns a 2-D array of axes."""
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False, layout="constrained", **kw
    )
    return fig, axes


def class_lines(ax, x, curves: dict, ylabel: str = "", logy: bool = False, legend: bool = True):
    """One line per class: ``curves[k]`` is a 1-D array, or ``(mean, lo, hi)`` for a band."""
    for k, y in curves.items():
        if isinstance(y, tuple):
            m, lo, hi = y
            ax.plot(x, m, color=CLASS_COLORS[k], label=str(k))
            ax.fill_between(x, lo, hi, color=CLASS_COLORS[k], alpha=0.15, lw=0)
        else:
            ax.plot(x, y, color=CLASS_COLORS[k], label=str(k))
    if logy:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    if legend:
        ax.legend(title="class", ncol=4, fontsize=7, title_fontsize=7)


def set_hist(ax, data: dict, bins=60, rng=None, logx=False, density=True, label_n=True):
    """Step histograms of the same quantity in several datasets (colour = dataset)."""
    vals = np.concatenate([np.asarray(v, float) for v in data.values()])
    vals = vals[np.isfinite(vals)]
    if rng is None:
        rng = np.quantile(vals, [0.002, 0.998])
    edges = np.geomspace(*rng, bins + 1) if logx else np.linspace(*rng, bins + 1)
    for name, v in data.items():
        v = np.asarray(v, float)
        lab = f"{name} (n={len(v)})" if label_n else name
        ax.hist(
            np.clip(v, *rng),
            edges,
            density=density,
            histtype="step",
            lw=1.6,
            color=SET_COLORS.get(name, INK2),
            label=lab,
        )
    if logx:
        ax.set_xscale("log")
    ax.legend()


def class_hist(ax, values, labels, classes, bins=50, rng=None, density=True):
    """Step histograms of one quantity for a few classes (colour = class)."""
    values = np.asarray(values, float)
    if rng is None:
        rng = np.quantile(values[np.isin(labels, classes)], [0.002, 0.998])
    for k in classes:
        ax.hist(
            np.clip(values[labels == k], *rng),
            bins,
            range=rng,
            density=density,
            histtype="step",
            lw=1.6,
            color=CLASS_COLORS[k],
            label=f"class {k}",
        )
    ax.legend()


def heatmap(
    ax,
    table: pd.DataFrame,
    center=None,
    vmin=None,
    vmax=None,
    fmt="{:.2f}",
    annotate=True,
    title: str = "",
    cbar: bool = True,
):
    """Annotated heatmap. ``center`` given -> diverging map around it, else sequential."""
    a = table.to_numpy(float)
    if center is not None:
        span = np.nanmax(np.abs(a - center)) if vmax is None else max(vmax - center, center - vmin)
        vmin, vmax, cmap = center - span, center + span, DIVERGING
    else:
        cmap = SEQUENTIAL
    im = ax.imshow(a, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(a.shape[1]), [str(c) for c in table.columns])
    ax.set_yticks(range(a.shape[0]), [str(i) for i in table.index])
    ax.grid(False)
    if annotate:
        lo, hi = im.get_clim()
        for (i, j), v in np.ndenumerate(a):
            if np.isfinite(v):
                dark = abs(v - (center if center is not None else lo)) > 0.6 * (hi - lo) / (
                    2 if center is not None else 1
                )
                ax.text(
                    j,
                    i,
                    fmt.format(v),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="#ffffff" if dark else INK,
                )
    if title:
        ax.set_title(title)
    if cbar:
        plt.colorbar(im, ax=ax, shrink=0.8)
    return im


def examples(
    x: np.ndarray, labels: np.ndarray, classes=range(8), n: int = 3, seed: int = 0, title: str = ""
):
    """Grid class x channel; each panel overlays the same ``n`` random samples of that class."""
    rng = np.random.default_rng(seed)
    classes = list(classes)
    fig, axes = grid(len(classes), 4, w=3.4, h=1.35, sharex=True)
    for r, k in enumerate(classes):
        idx = rng.choice(np.flatnonzero(labels == k), n, replace=False)
        for c in range(4):
            ax = axes[r, c]
            for e, j in enumerate(idx):
                ax.plot(x[j, c], color=EXAMPLE_COLORS[e], lw=0.9)
            ax.tick_params(labelsize=7)
            if r == 0:
                ax.set_title(f"ch{c}")
            if c == 0:
                ax.set_ylabel(f"class {k}", color=INK, fontweight="bold")
    if title:
        fig.suptitle(title)
    return fig


def grouped_bars(ax, table: pd.DataFrame, colors: dict | None = None, ylabel: str = ""):
    """Bars of ``table`` (rows = x categories, columns = series), one colour per column.

    The y axis gets 35 % headroom so the legend (top, one row) never covers a bar.
    """
    n = table.shape[1]
    width = 0.8 / n
    x = np.arange(len(table))
    for i, col in enumerate(table.columns):
        ax.bar(
            x + (i - (n - 1) / 2) * width,
            table[col],
            width * 0.92,
            color=(colors or SET_COLORS).get(col, INK2),
            label=str(col),
        )
    ax.set_xticks(x, [str(i) for i in table.index])
    ax.set_ylim(0, np.nanmax(table.to_numpy(float)) * 1.35)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=n)
