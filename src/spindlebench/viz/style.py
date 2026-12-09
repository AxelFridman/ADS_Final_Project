"""One visual system for every figure: palette, entity colours and matplotlib defaults."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from spindlebench.paths import ensure_dir, figures_dir

CATEGORICAL = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
INK_MUTED = "#9c9c9c"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
NEUTRAL = "#efefef"

SEQUENTIAL_BLUE = (
    "#cce3fd",
    "#9dc8f7",
    "#6aabf1",
    "#338ced",
    "#2370cd",
    "#1757ac",
    "#0e3d7e",
)
DIVERGING_POLES = ("#1757ac", "#dc3c3d")

DETECTOR_ORDER = ("rms", "dual_threshold", "yasa", "a7", "ml_filter")
DETECTOR_LABELS = {
    "rms": "RMS (Mölle 2002)",
    "dual_threshold": "Dual threshold (Andrillon/Ray)",
    "yasa": "YASA",
    "a7": "A7 (Lacourse 2019)",
    "ml_filter": "ML-filtered",
}
EXPERT_COLORS = {"expert1": INK, "expert2": INK_MUTED, "consensus": INK}
CONDITION_ORDER = ("placebo", "temazepam")
CONDITION_COLORS = {"placebo": INK_MUTED, "temazepam": CATEGORICAL[6]}


def detector_color(name: str) -> str:
    """Fixed colour per detector, assigned in palette order and never cycled by rank."""
    base = name.split(":")[0]
    if base in DETECTOR_ORDER:
        return CATEGORICAL[DETECTOR_ORDER.index(base)]
    return INK_SECONDARY


def detector_label(name: str) -> str:
    base, _, variant = name.partition(":")
    label = DETECTOR_LABELS.get(base, base)
    return f"{label} [{variant}]" if variant else label


def detector_palette(names: Iterable[str]) -> dict[str, str]:
    return {name: detector_color(name) for name in names}


def sequential_cmap(name: str = "spindlebench_blue") -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(name, SEQUENTIAL_BLUE)


def diverging_cmap(name: str = "spindlebench_diverging") -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        name, [DIVERGING_POLES[0], NEUTRAL, DIVERGING_POLES[1]]
    )


def apply_style(context: str = "notebook") -> None:
    """Install the house matplotlib style; `paper` shrinks fonts for the LaTeX report."""
    base = 10.5 if context == "notebook" else 8.5
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "figure.dpi": 110,
            "figure.figsize": (8.0, 4.2),
            "figure.constrained_layout.use": True,
            "savefig.dpi": 200,
            "savefig.facecolor": SURFACE,
            "savefig.bbox": "tight",
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": base,
            "axes.titlesize": base + 1.5,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlecolor": INK,
            "axes.labelsize": base,
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.facecolor": SURFACE,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.prop_cycle": mpl.cycler(color=list(CATEGORICAL)),
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "xtick.labelsize": base - 1,
            "ytick.labelsize": base - 1,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "legend.fontsize": base - 1,
            "legend.labelcolor": INK,
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "lines.markersize": 6.5,
            "patch.linewidth": 0.0,
            "image.cmap": "spindlebench_blue",
            "text.color": INK,
        }
    )


def save_figure(
    fig: plt.Figure,
    name: str,
    directory: Path | None = None,
    formats: Iterable[str] = ("png", "pdf"),
) -> list[Path]:
    """Write `fig` under the figures directory in each requested format."""
    target = ensure_dir(directory or figures_dir())
    written = []
    for extension in formats:
        path = target / f"{name}.{extension}"
        fig.savefig(path)
        written.append(path)
    return written


mpl.colormaps.register(sequential_cmap(), force=True)
mpl.colormaps.register(diverging_cmap(), force=True)
