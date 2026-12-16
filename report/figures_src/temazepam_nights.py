"""Figure 7: every subject's two nights, placebo and temazepam, scored five different ways."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from _common import DETECTORS, FILTER_LABEL, LABELS, NOTE, WIDTH, save

from spindlebench.paths import results_dir
from spindlebench.viz.style import INK_MUTED, apply_style, detector_color

NAME = "temazepam_nights.png"
CHANNEL = "EEG Fpz-Cz"
STAGES = "N2"
ARTIFACTS = "rejected"
SHOWN = (*DETECTORS, "filtered")
PANEL_LABELS = {**LABELS, "filtered": FILTER_LABEL}


def build():
    apply_style("report")
    nights = pd.read_csv(results_dir() / "sleep-edf" / "nights.csv")
    main = nights[
        (nights.channel == CHANNEL)
        & (nights.stage_set == STAGES)
        & (nights.artifacts == ARTIFACTS)
        & (nights.factor == 1.0)
    ]

    fig, axes = plt.subplots(1, len(SHOWN), figsize=(WIDTH, 2.7), sharex=True)
    for ax, name in zip(axes, SHOWN, strict=True):
        table = main[main.variant == name].pivot_table(
            index="subject", columns="condition", values="density"
        )
        up = int((table.temazepam > table.placebo).sum())
        for _, row in table.iterrows():
            rising = row.temazepam > row.placebo
            ax.plot(
                [0, 1],
                [row.placebo, row.temazepam],
                color=detector_color(name) if rising else INK_MUTED,
                lw=1.3,
                alpha=0.9 if rising else 0.6,
            )
        ax.set_xticks([0, 1], ["placebo", "pill"])
        ax.set_xlim(-0.2, 1.2)
        ax.grid(axis="x", visible=False)
        ax.text(
            0.5,
            1.04,
            f"{PANEL_LABELS[name]}\n{up} of {len(table)} up ({up / len(table):.0%})",
            transform=ax.transAxes,
            fontsize=NOTE,
            color=detector_color(name),
            ha="center",
            va="bottom",
        )
        print(f"{name:16s} {up} of {len(table)} up ({up / len(table):.0%})")
    axes[0].set_ylabel("spindles per minute of N2")
    return fig


if __name__ == "__main__":
    print("saved", save(build(), NAME))
