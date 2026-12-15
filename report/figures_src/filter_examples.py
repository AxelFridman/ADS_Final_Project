"""Figure 6: the candidate the filter was surest about, one it rejected, and the scores it gave all 428."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _common import save

from spindlebench.datasets.dreams import load_all
from spindlebench.dsp import bandpass
from spindlebench.paths import results_dir
from spindlebench.viz.style import CATEGORICAL, INK_MUTED, INK_SECONDARY, apply_style

NAME = "filter_examples.png"
PAD = 0.8
CLIP = 95.0


def build():
    apply_style("paper")
    blue, orange, red = CATEGORICAL[0], CATEGORICAL[1], CATEGORICAL[7]

    pred = pd.read_csv(results_dir() / "dreams" / "predictions.csv")
    records = {r.id: r for r in load_all(target_sf=200.0)}
    kept_true = pred[pred.label == 1].keep.mean()
    kept_false = pred[pred.label == 0].keep.mean()

    def fits(row):
        rec = records[row.recording]
        a, b = int((row.start - PAD) * rec.sf), int((row.end + PAD) * rec.sf)
        return np.abs(rec.signal[a:b]).max() < CLIP

    def first_fitting(table):
        for _, row in table.iterrows():
            if fits(row):
                return row
        return table.iloc[0]

    fig = plt.figure(figsize=(6.5, 2.35))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25], hspace=0.45, wspace=0.2)

    examples = [
        (
            first_fitting(pred[pred.label == 1].sort_values("probability", ascending=False)),
            "the experts marked this one",
        ),
        (
            first_fitting(pred[pred.label == 0].sort_values("probability")),
            "the experts marked nothing here",
        ),
    ]
    for k, (row, note) in enumerate(examples):
        rec = records[row.recording]
        sf = rec.sf
        a, b = int((row.start - PAD) * sf), int((row.end + PAD) * sf)
        t = np.arange(a, b) / sf - row.start
        ax = fig.add_subplot(gs[k, 0])
        ax.plot(t, rec.signal[a:b], lw=0.6, color=INK_MUTED)
        ax.plot(
            t,
            bandpass(rec.signal, sf, 11.0, 16.0)[a:b],
            lw=1.0,
            color=blue if row.label == 1 else red,
        )
        ax.axvspan(0, row.end - row.start, color=orange, alpha=0.18, lw=0)
        ax.set_xlim(t[0], t[-1])
        ax.set_ylim(-CLIP, CLIP)
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(f"score {row.probability:.2f} — {note}", fontsize=8)
        ax.set_xlabel("seconds" if k == 1 else "")
        if k == 0:
            ax.set_xticklabels([])

    ax2 = fig.add_subplot(gs[:, 1])
    rng = np.random.default_rng(0)
    for label, y, name, color in (
        (1, 1.0, "the experts called it a spindle", blue),
        (0, 0.0, "the experts called it nothing", red),
    ):
        part = pred[pred.label == label]
        ax2.scatter(
            part.probability,
            y + rng.uniform(-0.16, 0.16, len(part)),
            s=7,
            color=color,
            alpha=0.55,
            lw=0,
        )
        ax2.text(1.04, y, f"{name}\n{len(part)} candidates", fontsize=7.5, color=color, va="center")
    cut = float(pred.threshold.median())
    ax2.axvline(cut, color=INK_SECONDARY, lw=1.0, ls="--")
    ax2.text(
        cut, 1.52, "keep everything to the right", fontsize=7.5, color=INK_SECONDARY, ha="left"
    )
    ax2.annotate(
        "",
        xy=(0.42, 1.45),
        xytext=(0.17, 1.45),
        arrowprops=dict(arrowstyle="->", color=INK_SECONDARY, lw=0.8),
    )
    ax2.set_xlim(-0.03, 1.03)
    ax2.set_ylim(-0.45, 1.65)
    ax2.set_yticks([])
    ax2.set_xlabel("score the filter gives the candidate")
    ax2.grid(False)
    ax2.set_title(
        f"It keeps {kept_true:.0%} of the real spindles and throws away {1 - kept_false:.0%} of the rest"
    )

    print(f"kept {kept_true:.3f} of the real ones, dropped {1 - kept_false:.3f} of the rest")
    return fig


if __name__ == "__main__":
    print("saved", save(build(), NAME))
