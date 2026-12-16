"""Fixed-length windows around candidate events: broad trace, sigma trace and candidate extent."""

from __future__ import annotations

import numpy as np
import pandas as pd

from spindlebench.dsp import bandpass
from spindlebench.features import SIGMA_BAND

WINDOW = 5.0
BROAD_BAND = (0.3, 30.0)
CHANNELS = ("broad", "sigma", "candidate")


def traces(signal: np.ndarray, sf: float) -> np.ndarray:
    """The broad-band and sigma-band traces of a whole recording, shape (2, n_samples)."""
    signal = np.asarray(signal, dtype=float)
    return np.stack([bandpass(signal, sf, *BROAD_BAND), bandpass(signal, sf, *SIGMA_BAND)])


def window_bounds(candidates: pd.DataFrame, sf: float, length: float = WINDOW) -> np.ndarray:
    """First sample of a window of `length` seconds centred on each candidate."""
    centre = (candidates["start"].to_numpy(float) + candidates["end"].to_numpy(float)) / 2.0
    return np.round((centre - length / 2.0) * sf).astype(int)


def candidate_windows(
    candidates: pd.DataFrame, recording_traces: np.ndarray, sf: float, length: float = WINDOW
) -> np.ndarray:
    """Windows of shape (n, 3, round(length * sf)); samples outside the recording are zero."""
    n_samples = round(length * sf)
    n_traces, total = recording_traces.shape
    out = np.zeros((len(candidates), n_traces + 1, n_samples), dtype=np.float32)
    if len(candidates) == 0:
        return out
    first = window_bounds(candidates, sf, length)
    index = first[:, None] + np.arange(n_samples)[None, :]
    inside = (index >= 0) & (index < total)
    clipped = np.clip(index, 0, total - 1)
    for channel in range(n_traces):
        out[:, channel] = np.where(inside, recording_traces[channel][clipped], 0.0)
    times = index / sf
    start = candidates["start"].to_numpy(float)[:, None]
    end = candidates["end"].to_numpy(float)[:, None]
    out[:, n_traces] = (times >= start) & (times < end)
    return out
