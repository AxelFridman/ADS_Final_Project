"""Per-event spindle characteristics (Warby et al., 2014) and context features for classifiers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from spindlebench.dsp import bandpass, hilbert_envelope
from spindlebench.events import event_sample_bounds

SIGMA_BAND = (11.0, 16.0)
CONTEXT_BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 11.0),
    "sigma": (11.0, 16.0),
    "beta": (16.0, 30.0),
}


def characterize(
    events: pd.DataFrame,
    signal: np.ndarray,
    sf: float,
    sigma: np.ndarray | None = None,
) -> pd.DataFrame:
    """Frequency, amplitude, oscillation count and symmetry of every event.

    Frequency is the sampling rate over the mean interval between peaks of the 11-16 Hz signal,
    amplitude the largest peak-to-peak excursion of that signal, and symmetry the relative
    position (0 = start, 1 = end) of the largest absolute value inside the event.
    """
    signal = np.asarray(signal, dtype=float)
    sigma = bandpass(signal, sf, *SIGMA_BAND) if sigma is None else sigma
    i0, i1 = event_sample_bounds(events, sf, signal.size)
    columns = {
        name: np.full(len(events), np.nan)
        for name in (
            "frequency",
            "amplitude",
            "raw_amplitude",
            "sigma_rms",
            "oscillations",
            "symmetry",
        )
    }
    for k, (a, b) in enumerate(zip(i0, i1, strict=True)):
        segment = sigma[a:b]
        if segment.size < 3:
            continue
        inner = segment[1:-1]
        peaks = np.flatnonzero((inner > segment[:-2]) & (inner >= segment[2:])) + 1
        if peaks.size >= 2:
            columns["frequency"][k] = sf / np.mean(np.diff(peaks))
        columns["amplitude"][k] = segment.max() - segment.min()
        raw = signal[a:b]
        columns["raw_amplitude"][k] = raw.max() - raw.min()
        columns["sigma_rms"][k] = np.sqrt(np.mean(segment * segment))
        columns["oscillations"][k] = peaks.size
        columns["symmetry"][k] = np.argmax(np.abs(segment)) / max(segment.size - 1, 1)
    return pd.DataFrame(columns, index=events.index)


def centred_windows(
    events: pd.DataFrame, signal: np.ndarray, sf: float, window: float
) -> np.ndarray:
    """Stack of `window`-second segments centred on each event (edges padded by reflection)."""
    n = max(2, round(window * sf))
    half = n // 2
    pad = half + 1
    padded = np.pad(np.asarray(signal, dtype=float), pad, mode="reflect")
    centres = np.round((events["start"].to_numpy() + events["end"].to_numpy()) / 2 * sf)
    starts = centres.astype(np.int64) - half + pad
    return np.stack([padded[s : s + n] for s in starts]) if len(events) else np.empty((0, n))


def context_powers(
    events: pd.DataFrame, signal: np.ndarray, sf: float, window: float = 2.0
) -> pd.DataFrame:
    """Relative power of delta to beta in a window centred on each event, plus log total power."""
    segments = centred_windows(events, signal, sf, window)
    if segments.shape[0] == 0:
        return pd.DataFrame(columns=[*(f"rel_{b}" for b in CONTEXT_BANDS), "log_power"])
    segments = segments - segments.mean(axis=1, keepdims=True)
    taper = np.hanning(segments.shape[1])
    power = np.abs(np.fft.rfft(segments * taper, axis=1)) ** 2
    freqs = np.fft.rfftfreq(segments.shape[1], 1.0 / sf)
    total_band = (freqs >= 1.0) & (freqs <= 30.0)
    total = power[:, total_band].sum(axis=1)
    columns = {}
    for name, (low, high) in CONTEXT_BANDS.items():
        band = (freqs >= low) & (freqs < high)
        columns[f"rel_{name}"] = power[:, band].sum(axis=1) / np.maximum(total, 1e-12)
    columns["log_power"] = np.log10(np.maximum(total, 1e-12))
    return pd.DataFrame(columns, index=events.index)


def background_ratio(
    events: pd.DataFrame, sigma: np.ndarray, sf: float, span: float = 10.0
) -> np.ndarray:
    """Event sigma RMS over the sigma RMS of the surrounding `span` seconds without the event."""
    squared = np.concatenate(([0.0], np.cumsum(np.asarray(sigma, dtype=float) ** 2)))
    n = sigma.size
    i0, i1 = event_sample_bounds(events, sf, n)
    half = round(span * sf / 2)
    centre = (i0 + i1) // 2
    lo = np.clip(centre - half, 0, n)
    hi = np.clip(centre + half, 0, n)
    inside = squared[i1] - squared[i0]
    around = (squared[hi] - squared[lo]) - inside
    around_n = np.maximum((hi - lo) - (i1 - i0), 1)
    event_rms = np.sqrt(inside / np.maximum(i1 - i0, 1))
    background_rms = np.sqrt(np.maximum(around, 0) / around_n)
    return event_rms / np.maximum(background_rms, 1e-12)


def envelope_peak(events: pd.DataFrame, sigma: np.ndarray, sf: float) -> np.ndarray:
    """Maximum of the sigma-band Hilbert envelope inside each event (microvolts)."""
    envelope = hilbert_envelope(sigma)
    i0, i1 = event_sample_bounds(events, sf, sigma.size)
    return np.array([envelope[a:b].max() if b > a else np.nan for a, b in zip(i0, i1, strict=True)])
