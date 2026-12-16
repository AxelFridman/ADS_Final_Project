"""Figure 6: the score the filter gives each candidate, and what moving the cut-off costs."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _common import N_GOLD, NOTE, WIDTH, save

from spindlebench.paths import results_dir
from spindlebench.viz.style import CATEGORICAL, INK, INK_SECONDARY, apply_style

NAME = "filter_examples.png"
STEPS = np.round(np.arange(0.0, 1.001, 0.01), 2)


def build():
    apply_style("report")
    blue, red = CATEGORICAL[0], CATEGORICAL[7]

    pred = pd.read_csv(results_dir() / "dreams" / "predictions.csv")
    cut = float(pred.threshold.median())
    kept_true = pred[pred.label == 1].keep.mean()
    kept_false = pred[pred.label == 0].keep.mean()

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), width_ratios=[1.0, 1.0])

    ax = axes[0]
    rng = np.random.default_rng(0)
    for label, y, color in ((1, 1.0, blue), (0, 0.0, red)):
        part = pred[pred.label == label]
        ax.scatter(
            part.probability,
            y + rng.uniform(-0.2, 0.2, len(part)),
            s=9,
            color=color,
            alpha=0.55,
            lw=0,
        )
    ax.axvline(cut, color=INK_SECONDARY, lw=1.1, ls="--")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["not a spindle", "a spindle"])
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("score the filter gives the candidate")
    ax.grid(False)
    ax.text(
        cut + 0.03,
        1.48,
        "kept →",
        fontsize=NOTE,
        color=INK_SECONDARY,
        ha="left",
        va="center",
    )
    ax.text(
        1.0,
        0.42,
        f"{int((pred.label == 1).sum())} real\n{int((pred.label == 0).sum())} not",
        fontsize=NOTE,
        color=INK_SECONDARY,
        ha="right",
        va="center",
    )

    ax2 = axes[1]
    rows = []
    for t in STEPS:
        keep = pred.probability >= t
        rows.append(
            {
                "threshold": t,
                "tp": int((keep & (pred.label == 1)).sum()),
                "fp": int((keep & (pred.label == 0)).sum()),
            }
        )
    curve = pd.DataFrame(rows)
    ax2.plot(curve.threshold, curve.tp, lw=2.0, color=blue)
    ax2.plot(curve.threshold, curve.fp, lw=2.0, color=red)
    ax2.axhline(N_GOLD, color=INK, lw=1.0, ls=":")
    ax2.axvline(cut, color=INK_SECONDARY, lw=1.1, ls="--")
    at_cut = curve.iloc[int(np.argmin(np.abs(curve.threshold - cut)))]
    ax2.annotate(
        "real spindles kept",
        xy=(0.42, float(curve.loc[curve.threshold == 0.42, "tp"].iloc[0])),
        xytext=(4, 8),
        textcoords="offset points",
        fontsize=NOTE,
        color=blue,
    )
    ax2.annotate(
        "false ones kept",
        xy=(0.42, float(curve.loc[curve.threshold == 0.42, "fp"].iloc[0])),
        xytext=(4, 8),
        textcoords="offset points",
        fontsize=NOTE,
        color=red,
    )
    ax2.text(
        0.98,
        N_GOLD - 10,
        f"{N_GOLD} the experts marked",
        fontsize=NOTE,
        color=INK,
        ha="right",
        va="top",
    )
    ax2.text(
        cut + 0.03,
        165,
        "our cut-off",
        fontsize=NOTE,
        color=INK_SECONDARY,
        ha="left",
        va="center",
    )
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 400)
    ax2.set_xlabel("cut-off")
    ax2.set_ylabel("candidates kept")
    ax2.grid(axis="y")

    print(f"cut-off {cut:.2f} | at it: tp {int(at_cut.tp)} fp {int(at_cut.fp)}")
    print(f"kept {kept_true:.3f} of the real ones, dropped {1 - kept_false:.3f} of the rest")
    return fig


if __name__ == "__main__":
    print("saved", save(build(), NAME))
