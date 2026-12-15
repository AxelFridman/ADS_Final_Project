"""Figure 4: what each detector reports in three simulations where the true change is known."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from _common import DETECTORS, LABELS, save

from spindlebench.paths import results_dir
from spindlebench.viz.style import INK, INK_SECONDARY, apply_style, detector_color

NAME = "simulation_truth.png"
SCENARIOS = [
    ("density +25%", "We put in 25% more spindles"),
    ("amplitude +25%", "Same spindles, 25% taller"),
    ("sigma background", "Same spindles, noisier background"),
]


def build():
    apply_style("paper")
    oc = pd.read_csv(results_dir() / "simulation" / "operating_characteristics.csv")

    fig, ax = plt.subplots(figsize=(6.5, 2.75))
    ticks, labels = [], []
    y = 0.0
    for design, title in reversed(SCENARIOS):
        part = oc[oc.design == design].set_index("detector")
        truth = 100 * part.loc["truth", "median_relative_change"]
        top = y + len(DETECTORS) - 0.45
        ax.plot([truth, truth], [y - 0.45, top], color=INK, lw=1.2, zorder=2)
        ax.text(
            truth + 3, top + 0.1, f"the truth: {truth:+.0f}%", fontsize=7.5, color=INK, ha="left"
        )
        ax.text(-108, top + 0.12, title, fontsize=8.5, color=INK, fontweight="semibold")
        for name in reversed(DETECTORS):
            value = 100 * part.loc[name, "median_relative_change"]
            ax.plot([truth, value], [y, y], color=detector_color(name), lw=1.0, alpha=0.5, zorder=1)
            ax.scatter(
                [value], [y], s=36, color=detector_color(name), zorder=3, edgecolor="white", lw=0.6
            )
            ax.annotate(
                f"{value:+.0f}%",
                xy=(value, y),
                xytext=(0, -9),
                textcoords="offset points",
                fontsize=6.8,
                color=detector_color(name),
                ha="center",
            )
            ticks.append(y)
            labels.append(LABELS[name])
            y += 1.0
        y += 1.1

    ax.axvline(0, color=INK_SECONDARY, lw=0.8, ls=":", zorder=0)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_ylim(-1.0, y - 0.5)
    ax.set_xlim(-112, 126)
    ax.set_xlabel("change in spindles per minute that the detector reported (%)")
    ax.grid(axis="x")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title("What the four detectors report when we already know the answer")
    return fig


if __name__ == "__main__":
    print("saved", save(build(), NAME))
