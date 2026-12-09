"""Candidate windows drawn as a scorer sees them: two traces at a fixed microvolt scale."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIZE = 224
BROAD_SPAN = 100.0
SIGMA_SPAN = 40.0
PAPER = 1.0
SHADE = 0.85
INK = 0.0
OVERSAMPLE = 4


@dataclass(frozen=True)
class Display:
    """Image geometry and scale: each trace fills half the height, ±span µV from its midline.

    `gain` multiplies both spans' sensitivity, so gain 2 draws every deflection twice as tall,
    like halving the µV per division of a scoring screen.
    """

    size: int = SIZE
    broad_span: float = BROAD_SPAN
    sigma_span: float = SIGMA_SPAN
    gain: float = 1.0
    thickness: int = 2

    def spans(self) -> tuple[float, float]:
        return self.broad_span / self.gain, self.sigma_span / self.gain


def trace_rows(trace: np.ndarray, width: int, height: int, span: float) -> np.ndarray:
    """Lowest and highest pixel row each column's line segment touches, shape (2, width)."""
    trace = np.asarray(trace, dtype=float)
    points = width * OVERSAMPLE
    x = np.linspace(0.0, trace.size - 1.0, points)
    y = np.interp(x, np.arange(trace.size), trace)
    rows = (height - 1) / 2.0 * (1.0 - np.clip(y / span, -1.0, 1.0))
    columns = rows.reshape(width, OVERSAMPLE)
    previous = np.concatenate(([columns[0, 0]], columns[:-1, -1]))
    low = np.minimum(columns.min(axis=1), previous)
    high = np.maximum(columns.max(axis=1), previous)
    return np.stack([np.floor(low), np.ceil(high)]).astype(int)


def draw_trace(panel: np.ndarray, trace: np.ndarray, span: float, thickness: int) -> None:
    height, width = panel.shape
    low, high = trace_rows(trace, width, height, span)
    pad = (thickness - 1) // 2
    low = np.clip(low - pad, 0, height - 1)
    high = np.clip(high + thickness - 1 - pad, 0, height - 1)
    rows = np.arange(height)[:, None]
    panel[(rows >= low[None, :]) & (rows <= high[None, :])] = INK


def candidate_columns(extent: np.ndarray, width: int) -> np.ndarray:
    """Columns in which the candidate occupies at least half of the samples drawn there."""
    x = np.linspace(0.0, extent.size - 1.0, width * OVERSAMPLE)
    inside = np.asarray(extent, dtype=float)[np.round(x).astype(int)]
    return inside.reshape(width, OVERSAMPLE).mean(axis=1) >= 0.5


def render(window: np.ndarray, display: Display = Display()) -> np.ndarray:
    """One grayscale image in [0, 1]: broad trace on top, sigma trace below, candidate shaded."""
    broad, sigma, extent = np.asarray(window, dtype=float)
    size = display.size
    image = np.full((size, size), PAPER, dtype=np.float32)
    image[:, candidate_columns(extent, size)] = SHADE
    top, bottom = image[: size // 2], image[size // 2 :]
    broad_span, sigma_span = display.spans()
    draw_trace(top, broad, broad_span, display.thickness)
    draw_trace(bottom, sigma, sigma_span, display.thickness)
    return image


def render_many(windows: np.ndarray, display: Display = Display()) -> np.ndarray:
    """Images of shape (n, size, size) for windows of shape (n, 3, n_samples)."""
    out = np.empty((len(windows), display.size, display.size), dtype=np.float32)
    for i, window in enumerate(windows):
        out[i] = render(window, display)
    return out
