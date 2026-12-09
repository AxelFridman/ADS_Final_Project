"""Synthetic spindles: parameter distributions, placement and waxing-waning waveforms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from spindlebench.events import empty_events, make_events

Envelope = Literal["hann", "gaussian"]


@dataclass(frozen=True)
class SpindleDistribution:
    """Spindle parameters; defaults follow Warby et al.'s (2014) gold-standard spindles.

    Durations are log-normal around 0.75 s and clipped to 0.5-2 s, frequency is normal
    (13.3 +/- 1.0 Hz), peak-to-peak amplitude normal (27 +/- 11 uV, floored at 8 uV).
    """

    density: float = 2.3
    duration_median: float = 0.75
    duration_sigma: float = 0.3
    duration_range: tuple[float, float] = (0.5, 2.0)
    frequency_mean: float = 13.3
    frequency_sd: float = 1.0
    frequency_range: tuple[float, float] = (9.0, 17.0)
    amplitude_mean: float = 27.0
    amplitude_sd: float = 11.0
    amplitude_floor: float = 8.0
    chirp: float = 0.0
    envelope: Envelope = "hann"
    min_gap: float = 1.0

    def sample_parameters(self, count: int, rng: np.random.Generator) -> pd.DataFrame:
        durations = np.clip(
            rng.lognormal(np.log(self.duration_median), self.duration_sigma, count),
            *self.duration_range,
        )
        frequencies = np.clip(
            rng.normal(self.frequency_mean, self.frequency_sd, count), *self.frequency_range
        )
        amplitudes = np.maximum(
            rng.normal(self.amplitude_mean, self.amplitude_sd, count), self.amplitude_floor
        )
        return pd.DataFrame(
            {"duration": durations, "frequency": frequencies, "amplitude": amplitudes}
        )

    def sample(self, total: float, rng: np.random.Generator, margin: float = 2.0) -> pd.DataFrame:
        """Spindle events over `total` seconds: Poisson count, non-overlapping onsets."""
        count = rng.poisson(self.density * total / 60.0)
        params = self.sample_parameters(count, rng)
        onsets = place_events(params["duration"].to_numpy(), total, rng, self.min_gap, margin)
        keep = ~np.isnan(onsets)
        if not keep.any():
            return empty_events().assign(frequency=[], amplitude=[])
        params = params.loc[keep]
        onsets = onsets[keep]
        return make_events(
            onsets,
            onsets + params["duration"].to_numpy(),
            frequency=params["frequency"].to_numpy(),
            amplitude=params["amplitude"].to_numpy(),
        )


def place_events(
    durations: np.ndarray,
    total: float,
    rng: np.random.Generator,
    min_gap: float = 1.0,
    margin: float = 2.0,
    attempts: int = 200,
) -> np.ndarray:
    """Random onsets keeping `min_gap` seconds between events; NaN where no room was found."""
    onsets = np.full(durations.size, np.nan)
    taken: list[tuple[float, float]] = []
    for i, duration in enumerate(durations):
        for _ in range(attempts):
            start = rng.uniform(margin, max(margin, total - margin - duration))
            end = start + duration
            if all(end + min_gap <= a or start >= b + min_gap for a, b in taken):
                onsets[i] = start
                taken.append((start, end))
                break
    return onsets


SUPPORT = {"hann": 2.0, "gaussian": 6.0 / 2.3548}


def waveform(
    duration: float,
    frequency: float,
    amplitude: float,
    sf: float,
    envelope: Envelope = "hann",
    chirp: float = 0.0,
    phase: float = 0.0,
) -> np.ndarray:
    """Waxing-waning sinusoid whose envelope is above half its peak for `duration` seconds.

    Experts mark the visible part of a spindle, so `duration` is the full width at half
    maximum; the waveform itself is longer (twice as long for a Hann envelope, +/-3 SD for a
    Gaussian one). The peak-to-peak amplitude is close to `amplitude`.
    """
    if envelope not in SUPPORT:
        raise ValueError(f"unknown envelope {envelope!r}")
    support = duration * SUPPORT[envelope]
    n = max(3, round(support * sf))
    t = np.arange(n) / sf
    if envelope == "hann":
        shape = np.hanning(n)
    else:
        centre = (n - 1) / 2 / sf
        shape = np.exp(-0.5 * ((t - centre) / (duration / 2.3548)) ** 2)
    instantaneous = frequency + chirp * (t - support / 2)
    angle = 2 * np.pi * np.cumsum(instantaneous) / sf + phase
    return amplitude / 2.0 * shape * np.sin(angle)


def lead_in(duration: float, envelope: Envelope = "hann") -> float:
    """Seconds between the start of the waveform and the start of its half-maximum part."""
    return duration * (SUPPORT[envelope] - 1.0) / 2.0


def insert(
    signal: np.ndarray,
    sf: float,
    events: pd.DataFrame,
    rng: np.random.Generator | None = None,
    envelope: Envelope = "hann",
    chirp: float = 0.0,
) -> np.ndarray:
    """Add one waveform per event so that its half-maximum part spans [start, end)."""
    out = np.array(signal, dtype=float, copy=True)
    rng = rng or np.random.default_rng(0)
    for row in events.itertuples():
        wave = waveform(
            row.duration,
            row.frequency,
            row.amplitude,
            sf,
            envelope,
            chirp,
            phase=rng.uniform(0, 2 * np.pi),
        )
        start = round((row.start - lead_in(row.duration, envelope)) * sf)
        first = max(0, -start)
        stop = min(out.size, start + wave.size)
        if stop > max(start, 0):
            out[max(start, 0) : stop] += wave[first : first + stop - max(start, 0)]
    return out
