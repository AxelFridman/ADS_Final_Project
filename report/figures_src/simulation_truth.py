"""Figure 4: what each detector reports in three simulations where we know what we changed."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _common import DETECTORS, LABELS, NOTE, WIDTH, save

from spindlebench.paths import results_dir
from spindlebench.viz.style import INK, INK_MUTED, INK_SECONDARY, apply_style, detector_color

NAME = "simulation_truth.png"
SCENARIOS = [
    ("density +25%", "we inserted 25% more spindles"),
    ("amplitude +25%", "same spindles, 25% taller"),
    ("sigma background", "same spindles, noisier background"),
]
ROWS = ("truth", *DETECTORS)
ROW_LABELS = {"truth": "counting what we put in", **LABELS}
BAND = (10, 90)


def build():
    apply_style("report")
    trials = pd.read_csv(results_dir() / "simulation" / "trials.csv")
    null = 100 * trials[(trials.design == "no effect")].median_relative_change
    null_lo, null_hi = np.percentile(null, BAND)

    fig, ax = plt.subplots(figsize=(WIDTH, 3.8))
    ax.axvspan(null_lo, null_hi, color=INK_MUTED, alpha=0.18, lw=0, zorder=0)
    ticks, labels = [], []
    y = 0.0
    for design, title in reversed(SCENARIOS):
        part = trials[trials.design == design]
        top = y + len(ROWS) - 0.4
        ax.text(-112, top + 0.45, title, fontsize=NOTE + 0.5, color=INK, fontweight="semibold")
        for name in reversed(ROWS):
            values = 100 * part[part.detector == name].median_relative_change.to_numpy()
            lo, mid, hi = np.percentile(values, [BAND[0], 50, BAND[1]])
            colour = INK if name == "truth" else detector_color(name)
            ax.plot(
                [lo, hi], [y, y], color=colour, lw=1.6, alpha=0.45, zorder=2, solid_capstyle="round"
            )
            ax.scatter([mid], [y], s=42, color=colour, zorder=3, edgecolor="white", lw=0.7)
            ax.annotate(
                f"{mid:+.0f}%",
                xy=(hi, y),
                xytext=(7, -1),
                textcoords="offset points",
                fontsize=NOTE,
                color=colour,
                va="center",
            )
            ticks.append(y)
            labels.append(ROW_LABELS[name])
            y += 1.0
        y += 1.3

    ax.axvline(0, color=INK_SECONDARY, lw=1.0, ls=":", zorder=1)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_ylim(-1.9, y - 0.3)
    ax.set_xlim(-118, 168)
    ax.set_xticks([-100, -50, 0, 50, 100])
    ax.set_xticklabels(["−100%", "−50%", "0", "+50%", "+100%"])
    ax.set_xlabel("change in spindles per minute that the detector reported")
    ax.grid(axis="x")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.text(
        null_hi + 4,
        -1.5,
        "where a drug that does nothing lands",
        fontsize=NOTE,
        color=INK_SECONDARY,
        ha="left",
        va="center",
    )

    print(f"null band {null_lo:+.0f}% to {null_hi:+.0f}%")
    for design, _ in SCENARIOS:
        part = trials[trials.design == design]
        row = {
            name: np.percentile(
                100 * part[part.detector == name].median_relative_change, [10, 50, 90]
            ).round(0)
            for name in ROWS
        }
        print(design, row)
    return fig


if __name__ == "__main__":
    print("saved", save(build(), NAME))
