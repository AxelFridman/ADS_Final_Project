"""Figure 3: the share of the experts' spindles each detector found, by how tall the spindle is."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _common import DETECTORS, LABELS, NOTE, WIDTH, detector_events, save

from spindlebench.datasets.dreams import load_all
from spindlebench.dsp import bandpass
from spindlebench.evaluation.gold import gold_standard
from spindlebench.staging import NREM
from spindlebench.viz.style import apply_style, detector_color

NAME = "missed_small.png"
BINS = 5
IOU = 0.2


def build():
    apply_style("report")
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
    sizes = found.groupby("bin").size()

    fig, ax = plt.subplots(figsize=(WIDTH, 2.7))
    for name in DETECTORS:
        recall = found.groupby("bin")[name].mean()
        ax.plot(centres, recall, marker="o", ms=5, lw=1.8, color=detector_color(name))
        ax.annotate(
            LABELS[name],
            xy=(centres.iloc[-1] + 1.2, recall.iloc[-1]),
            fontsize=NOTE,
            color=detector_color(name),
            va="center",
        )
    ax.set_xlim(centres.min() - 3, centres.max() + 13)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xticks([20, 30, 40, 50])
    ax.set_xlabel("height of the expert's spindle (µV, peak to peak in 11–16 Hz)")
    ax.set_ylabel("share of them found")
    ax.grid(axis="y")

    print(
        f"{len(found)} expert spindles, {found.amplitude.min():.0f}-{found.amplitude.max():.0f} µV"
    )
    print("group centres", [round(c) for c in centres], "sizes", list(sizes))
    for name in DETECTORS:
        recall = found.groupby("bin")[name].mean()
        print(
            f"{name:16s} smallest fifth {recall.iloc[0]:.0%}  biggest fifth {recall.iloc[-1]:.0%}"
        )
    return fig


if __name__ == "__main__":
    print("saved", save(build(), NAME))
