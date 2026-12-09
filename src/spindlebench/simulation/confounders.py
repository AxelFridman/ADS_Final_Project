"""Non-spindle transients that fool detectors: alpha bursts, muscle bursts, K-complexes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from spindlebench.events import empty_events, make_events
from spindlebench.simulation.background import band_noise
from spindlebench.simulation.spindles import place_events, waveform


@dataclass(frozen=True)
class BurstDistribution:
    """Rate (per minute), duration range and amplitude of a family of transients."""

    rate: float
    duration_range: tuple[float, float]
    amplitude: float

    def sample(self, total: float, rng: np.random.Generator) -> pd.DataFrame:
        count = rng.poisson(self.rate * total / 60.0)
        durations = rng.uniform(*self.duration_range, count)
        onsets = place_events(durations, total, rng, min_gap=0.5)
        keep = ~np.isnan(onsets)
        if not keep.any():
            return empty_events()
        return make_events(onsets[keep], onsets[keep] + durations[keep])


ALPHA = BurstDistribution(rate=0.5, duration_range=(1.0, 3.0), amplitude=30.0)
MUSCLE = BurstDistribution(rate=0.5, duration_range=(0.5, 2.0), amplitude=20.0)
K_COMPLEX = BurstDistribution(rate=1.0, duration_range=(0.6, 1.0), amplitude=100.0)


def add_alpha_bursts(
    signal: np.ndarray, sf: float, events: pd.DataFrame, amplitude: float, rng: np.random.Generator
) -> np.ndarray:
    """Waxing-waning 8.5-11.5 Hz bursts, the classic arousal intrusion into sleep."""
    out = np.array(signal, dtype=float, copy=True)
    for row in events.itertuples():
        wave = waveform(
            row.duration / 2.0,
            rng.uniform(8.5, 11.5),
            amplitude,
            sf,
            "hann",
            0.0,
            rng.uniform(0, 6.3),
        )
        start = round(row.start * sf)
        stop = min(out.size, start + wave.size)
        out[start:stop] += wave[: stop - start]
    return out


def add_muscle_bursts(
    signal: np.ndarray, sf: float, events: pd.DataFrame, amplitude: float, rng: np.random.Generator
) -> np.ndarray:
    """Broadband high-frequency bursts (20 Hz to Nyquist) with smooth on- and offsets."""
    out = np.array(signal, dtype=float, copy=True)
    nyquist = sf / 2.0
    for row in events.itertuples():
        n = max(2, round(row.duration * sf))
        burst = band_noise(n, sf, (20.0, nyquist * 0.95), rng, rms=amplitude / 2.0)
        start = round(row.start * sf)
        stop = min(out.size, start + n)
        out[start:stop] += (burst * np.hanning(n))[: stop - start]
    return out


def k_complex_waveform(duration: float, amplitude: float, sf: float) -> np.ndarray:
    """Sharp negative wave followed by a slower positive one (biphasic, ~1 Hz)."""
    n = max(4, round(duration * sf))
    t = np.linspace(0.0, 1.0, n)
    negative = -np.exp(-0.5 * ((t - 0.3) / 0.08) ** 2)
    positive = 0.6 * np.exp(-0.5 * ((t - 0.65) / 0.15) ** 2)
    shape = negative + positive
    return amplitude * shape / (shape.max() - shape.min())


def add_k_complexes(
    signal: np.ndarray, sf: float, events: pd.DataFrame, amplitude: float, rng: np.random.Generator
) -> np.ndarray:
    out = np.array(signal, dtype=float, copy=True)
    for row in events.itertuples():
        wave = k_complex_waveform(row.duration, amplitude * rng.uniform(0.7, 1.3), sf)
        start = round(row.start * sf)
        stop = min(out.size, start + wave.size)
        out[start:stop] += wave[: stop - start]
    return out
