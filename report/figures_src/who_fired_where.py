"""Figure 2: one window of DREAMS excerpt 1, the RMS rule drawn out, and what each detector said."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from _common import DETECTORS, LABELS, NOTE, WIDTH, detector_events, dreams_records, save

from spindlebench.detectors.base import runs as threshold_runs
from spindlebench.detectors.rms import RMSDetector
from spindlebench.dsp import bandpass
from spindlebench.evaluation.gold import gold_standard
from spindlebench.staging import NREM
from spindlebench.viz.style import (
    CATEGORICAL,
    INK,
    INK_SECONDARY,
    apply_style,
    detector_color,
)

NAME = "who_fired_where.png"
EXCERPT = 1
START = 626.0
SPAN = 25.0
IOU = 0.2


def _overlaps(table, start, end):
    return table[(table.end > start) & (table.start < end)]


def _matched(table, start, end):
    for a, b in zip(table.start, table.end, strict=False):
        inter = min(end, b) - max(start, a)
        if inter > 0 and inter / (max(end, b) - min(start, a)) > IOU:
            return True
    return False


def build():
    apply_style("report")
    rec = dreams_records()[EXCERPT]
    sf = rec.sf
    expert = gold_standard(rec, "union", stages=NREM).events.reset_index(drop=True)
    det = {name: detector_events(name, EXCERPT) for name in DETECTORS}

    end = START + SPAN
    a, b = int(START * sf), int(end * sf)
    t = np.arange(a, b) / sf - START
    sigma = bandpass(rec.signal, sf, 11.0, 16.0)

    rms = RMSDetector()
    _, envelope = rms.envelope(rec.signal, sf)
    threshold = rms.threshold(sigma, envelope, rec.stage_mask(NREM))

    fig = plt.figure(figsize=(WIDTH, 3.9))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 0.95, 1.15])

    ax = fig.add_subplot(gs[0])
    ax.plot(t, rec.signal[a:b], lw=0.6, color=INK)
    for s, e in zip(expert.start, expert.end, strict=False):
        if e > START and s < end:
            ax.axvspan(s - START, e - START, color=CATEGORICAL[1], alpha=0.25, lw=0)
    marks = expert[(expert.start >= START) & (expert.end <= end)]
    ax.set_xlim(0, SPAN)
    ax.set_xticklabels([])
    ax.set_ylabel("µV")
    ax.grid(False)

    ax2 = fig.add_subplot(gs[1])
    ax2.plot(t, envelope[a:b], lw=1.0, color=INK_SECONDARY)
    ax2.axhline(threshold, color=CATEGORICAL[7], lw=1.1, ls="--")
    ax2.fill_between(
        t,
        threshold,
        envelope[a:b],
        where=envelope[a:b] > threshold,
        color=CATEGORICAL[7],
        alpha=0.25,
        lw=0,
    )
    ax2.set_xlim(0, SPAN)
    ax2.set_ylim(0, 14)
    ax2.set_xticklabels([])
    ax2.set_ylabel("µV")
    ax2.grid(False)
    ax2.text(
        SPAN - 0.3,
        threshold + 0.5,
        f"RMS fires above this line ({threshold:.0f} µV)",
        fontsize=NOTE,
        color=CATEGORICAL[7],
        ha="right",
        va="bottom",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.8),
    )

    starts, ends = threshold_runs(envelope > threshold)
    inside = (starts / sf > START) & (starts / sf < end)
    crossings = int(inside.sum())
    longest = 0.0
    if inside.any():
        lengths = (ends - starts)[inside] / sf
        k = int(np.argmax(lengths))
        longest = float(lengths[k])
        peak_at = (starts[inside][k] / sf - START) + lengths[k] / 2
        ax2.annotate(
            f"the longest crossing lasts {longest:.1f} s,\nand a spindle has to last 0.5 s",
            xy=(peak_at + 0.2, threshold + 1.6),
            xytext=(peak_at + 1.2, threshold + 3.4),
            fontsize=NOTE,
            color=INK_SECONDARY,
            arrowprops=dict(arrowstyle="->", color=INK_SECONDARY, lw=0.8),
        )

    ax3 = fig.add_subplot(gs[2])
    rows = [("expert", expert, INK)] + [(n, det[n], detector_color(n)) for n in DETECTORS]
    for k, (name, table, color) in enumerate(rows):
        y = len(rows) - k - 1
        for s, e in zip(table.start, table.end, strict=False):
            if e > START and s < end:
                ax3.barh(
                    y, e - s, left=s - START, height=0.52, color=color, edgecolor="white", lw=0.6
                )
        ax3.text(
            -0.4,
            y,
            "experts" if name == "expert" else LABELS[name],
            ha="right",
            va="center",
            color=INK if name == "expert" else color,
        )
    ax3.set_ylim(-0.6, len(rows) - 0.3)
    ax3.set_xlim(0, SPAN)
    ax3.set_yticks([])
    ax3.set_xlabel("seconds")
    ax3.grid(False)
    ax3.spines["left"].set_visible(False)

    counts = {n: len(_overlaps(det[n], START, end)) for n in DETECTORS}
    extra = [
        (s, e)
        for s, e in zip(
            *[_overlaps(det["yasa"], START, end)[c] for c in ("start", "end")], strict=False
        )
        if not _matched(expert, s, e)
    ]
    if extra:
        s, e = extra[-1]
        ax3.annotate(
            "the experts did not mark this one",
            xy=((s + e) / 2 - START, 1.4),
            xytext=(-30, 26),
            textcoords="offset points",
            fontsize=NOTE,
            color=INK_SECONDARY,
            ha="right",
            arrowprops=dict(
                arrowstyle="->", color=INK_SECONDARY, lw=0.8, connectionstyle="arc3,rad=0.25"
            ),
        )

    hits = sum(_matched(det["a7"], s, e) for s, e in zip(marks.start, marks.end, strict=False))
    silent = [LABELS[n] for n in DETECTORS if counts[n] == 0]
    print(f"threshold {threshold:.1f} µV | crossings {crossings} | longest {longest:.2f} s")
    print(f"experts marked {len(marks)} | A7 matched {hits} | YASA fired {counts['yasa']}")
    print(f"found nothing: {', '.join(silent) if silent else 'none'}")
    return fig


if __name__ == "__main__":
    print("saved", save(build(), NAME))
