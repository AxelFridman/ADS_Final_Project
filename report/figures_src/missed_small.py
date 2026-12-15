"""Figure 3: how often each detector finds an expert spindle, by how tall that spindle is."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _common import DETECTORS, LABELS, detector_events, save

from spindlebench.datasets.dreams import load_all
from spindlebench.dsp import bandpass
from spindlebench.evaluation.gold import gold_standard
from spindlebench.staging import NREM
from spindlebench.viz.style import apply_style, detector_color

NAME = "missed_small.png"
BINS = 5
IOU = 0.2


def build():
    apply_style("paper")
    rows = []
    for rec in load_all(target_sf=200.0):
        number = int("".join(c for c in rec.id if c.isdigit()))
        gold = gold_standard(rec, "union", stages=NREM)
        sigma = bandpass(rec.signal, rec.sf, 11.0, 16.0)
        det = {name: detector_events(name, number) for name in DETECTORS}
        for s, e in zip(gold.events.start, gold.events.end, strict=False):
            row = {"amplitude": np.ptp(sigma[int(s * rec.sf) : int(e * rec.sf)])}
            for name, table in det.items():
                inter = np.minimum(e, table.end) - np.maximum(s, table.start)
                union = np.maximum(e, table.end) - np.minimum(s, table.start)
                row[name] = bool(((inter > 0) & (inter / union > IOU)).any())
            rows.append(row)

    found = pd.DataFrame(rows)
    found["bin"] = pd.qcut(found.amplitude, BINS, labels=False)
    centres = found.groupby("bin").amplitude.median()

    fig, ax = plt.subplots(figsize=(3.15, 2.45))
    for name in DETECTORS:
        recall = found.groupby("bin")[name].mean()
        ax.plot(
            centres,
            recall,
            marker="o",
            ms=4,
            lw=1.4,
            color=detector_color(name),
            label=LABELS[name],
        )
        ax.annotate(
            LABELS[name],
            xy=(centres.iloc[-1] + 0.6, recall.iloc[-1]),
            fontsize=7.5,
            color=detector_color(name),
            va="center",
        )
    ax.set_xlim(centres.min() - 2, centres.max() + 13)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["none", "a quarter", "half", "three quarters", "all"])
    ax.set_xlabel("how tall the expert's spindle was (µV)")
    ax.set_title("Small spindles get missed by everyone")
    ax.grid(axis="y")

    print(
        f"{len(found)} expert spindles, {found.amplitude.min():.0f}-{found.amplitude.max():.0f} µV"
    )
    for name in DETECTORS:
        recall = found.groupby("bin")[name].mean()
        print(
            f"{name:16s} smallest fifth {recall.iloc[0]:.0%}  biggest fifth {recall.iloc[-1]:.0%}"
        )
    return fig


if __name__ == "__main__":
    print("saved", save(build(), NAME))
