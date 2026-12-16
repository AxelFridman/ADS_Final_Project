"""Judging candidate spindles from the trace as an image or as a 1D window.

Rendering and windows need only NumPy; the networks in `spindlebench.vision.nets` need the
optional ``vision`` extra (torch and torchvision).
"""

from spindlebench.vision.render import Display, render, render_many
from spindlebench.vision.windows import CHANNELS, WINDOW, candidate_windows, traces

__all__ = [
    "CHANNELS",
    "WINDOW",
    "Display",
    "candidate_windows",
    "render",
    "render_many",
    "traces",
]
