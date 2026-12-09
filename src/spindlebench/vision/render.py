"""Candidate windows drawn as a scorer sees them: two traces at a fixed microvolt scale.

The stacked layout draws both traces in one grey image with a blank band between them; the
channels layout gives each trace the full image height in its own colour channel, with the
candidate shading in the third, so no part of the image is empty by construction. The split
layout cuts the stacked image into its two panels, one image per trace, each with the candidate
shading, to be read by the network one at a time.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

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
    layout: str = "stacked"
    shade: bool = True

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
    """One image in [0, 1]: (size, size) stacked, (3, size, size) channels, (2, size/2, size) split."""
    if display.layout == "channels":
        return render_channels(window, display)
    if display.layout == "split":
        image = render(window, replace(display, layout="stacked"))
        half = display.size // 2
        return np.stack([image[:half], image[half:]])
    broad, sigma, extent = np.asarray(window, dtype=float)
    size = display.size
    image = np.full((size, size), PAPER, dtype=np.float32)
    if display.shade:
        image[:, candidate_columns(extent, size)] = SHADE
    top, bottom = image[: size // 2], image[size // 2 :]
    broad_span, sigma_span = display.spans()
    draw_trace(top, broad, broad_span, display.thickness)
    draw_trace(bottom, sigma, sigma_span, display.thickness)
    return image


def render_channels(window: np.ndarray, display: Display = Display()) -> np.ndarray:
    """Broad trace, sigma trace and candidate shading as three full-height channels."""
    broad, sigma, extent = np.asarray(window, dtype=float)
    size = display.size
    image = np.full((3, size, size), PAPER, dtype=np.float32)
    broad_span, sigma_span = display.spans()
    draw_trace(image[0], broad, broad_span, display.thickness)
    draw_trace(image[1], sigma, sigma_span, display.thickness)
    if display.shade:
        image[2][:, candidate_columns(extent, size)] = SHADE
    return image


def render_many(windows: np.ndarray, display: Display = Display()) -> np.ndarray:
    """Images of shape (n, *shape of one rendered image)."""
    shape = (display.size, display.size)
    if display.layout == "channels":
        shape = (3, *shape)
    elif display.layout == "split":
        shape = (2, display.size // 2, display.size)
    out = np.empty((len(windows), *shape), dtype=np.float32)
    for i, window in enumerate(windows):
        out[i] = render(window, display)
    return out
