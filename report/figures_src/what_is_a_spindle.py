"""Figure 1: one DREAMS excerpt, one spindle up close, and three spindles to scale."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from _common import dreams_records, save

from spindlebench.dsp import bandpass
from spindlebench.viz.style import CATEGORICAL, INK, INK_MUTED, INK_SECONDARY, apply_style

NAME = "what_is_a_spindle.png"
EXCERPT = 1
WINDOW = 20.0


def build():
    apply_style("paper")
    blue, orange = CATEGORICAL[0], CATEGORICAL[1]

    rec = dreams_records()[EXCERPT]
    sf = rec.sf
    sigma = bandpass(rec.signal, sf, 11.0, 16.0)
    ev = rec.annotations["expert1"].copy()
    ev["amp"] = [
        np.ptp(sigma[int(s * sf) : int(e * sf)]) for s, e in zip(ev.start, ev.end, strict=False)
    ]
    order = ev.sort_values("amp", ascending=False)

    fig = plt.figure(figsize=(6.5, 3.6))
    gs = fig.add_gridspec(3, 3, height_ratios=[0.95, 1.15, 0.9])

    row = order.iloc[0]
    start = row.start - 9.0
    a, b = int(start * sf), int((start + WINDOW) * sf)
    t = np.arange(a, b) / sf - start

    ax = fig.add_subplot(gs[0, :])
    ax.plot(t, rec.signal[a:b], lw=0.6, color=INK)
    inside = ev[(ev.start > start) & (ev.end < start + WINDOW)]
    for s, e in zip(inside.start, inside.end, strict=False):
        ax.axvspan(s - start, e - start, color=orange, alpha=0.25, lw=0)
    ax.set_xlim(0, WINDOW)
    ax.set_ylabel("µV")
    ax.set_xlabel("seconds")
    ax.set_title(
        f"Twenty seconds of real sleep. The expert marked {len(inside)} short bursts (orange) as spindles"
    )
    ax.grid(False)

    pad = 0.9
    a, b = int((row.start - pad) * sf), int((row.end + pad) * sf)
    tz = np.arange(a, b) / sf - row.start
    width = row.end - row.start
    ax2 = fig.add_subplot(gs[1, :])
    ax2.plot(tz, rec.signal[a:b], lw=0.7, color=INK_MUTED, label="the EEG as recorded")
    ax2.plot(tz, sigma[a:b], lw=1.1, color=blue, label="only the 11–16 Hz part")
    ax2.axvspan(0, width, color=orange, alpha=0.2, lw=0)
    ax2.set_xlim(tz[0], width + 0.75)
    ax2.set_ylim(-95, 95)
    ax2.legend(loc="lower right", frameon=False, ncol=2, fontsize=7.5)
    ax2.set_ylabel("µV")
    ax2.set_xlabel("seconds from the start of the spindle")
    ax2.annotate(
        "",
        xy=(0, 78),
        xytext=(width, 78),
        arrowprops=dict(arrowstyle="<->", color=INK_SECONDARY, lw=0.9),
    )
    ax2.text(width / 2, 82, f"{width:.1f} s long", ha="center", fontsize=7.5, color=INK_SECONDARY)
    mark = width + 0.22
    ax2.annotate(
        "",
        xy=(mark, -row.amp / 2),
        xytext=(mark, row.amp / 2),
        arrowprops=dict(arrowstyle="<->", color=INK_SECONDARY, lw=0.9),
    )
    ax2.text(
        mark + 0.06,
        0,
        f"{row.amp:.0f} µV\ntall",
        fontsize=7.5,
        color=INK_SECONDARY,
        va="center",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.0),
    )
    ax2.set_title("Up close: about twelve waves a second, growing and fading inside one second")
    ax2.grid(False)

    picks = [
        (order.iloc[0], "the biggest here"),
        (order.iloc[len(order) // 2], "a middling one"),
        (order.iloc[-1], "the smallest here"),
    ]
    for k, (r, label) in enumerate(picks):
        ax3 = fig.add_subplot(gs[2, k])
        a, b = int((r.start - 0.35) * sf), int((r.end + 0.35) * sf)
        tt = np.arange(a, b) / sf - r.start
        ax3.plot(tt, sigma[a:b], lw=0.85, color=blue)
        ax3.set_ylim(-48, 48)
        ax3.set_xlim(-0.4, 2.1)
        ax3.set_title(f"{label}: {r.amp:.0f} µV", fontsize=8)
        ax3.grid(False)
        ax3.set_yticks([-40, 0, 40] if k == 0 else [])
        ax3.set_xlabel("seconds" if k == 1 else "")
        if k == 0:
            ax3.set_ylabel("µV")

    print(f"smallest {order.iloc[-1].amp:.1f} µV, biggest {order.iloc[0].amp:.1f} µV")
    return fig


if __name__ == "__main__":
    print("saved", save(build(), NAME))
