import os

import numpy as np
import pytest

os.environ.setdefault("MPLBACKEND", "Agg")

from spindlebench.events import make_events


def pink_noise(n: int, sf: float, rng: np.random.Generator, rms: float) -> np.ndarray:
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1.0 / sf)
    spectrum[0] = 0.0
    spectrum[1:] /= np.sqrt(freqs[1:])
    x = np.fft.irfft(spectrum, n)
    return x / x.std() * rms


def insert_spindles(x, sf, onsets, durations, frequency=13.0, amplitude=30.0):
    x = x.copy()
    for onset, duration in zip(onsets, durations, strict=True):
        n = round(duration * sf)
        t = np.arange(n) / sf
        start = round(onset * sf)
        x[start : start + n] += amplitude * np.hanning(n) * np.sin(2 * np.pi * frequency * t)
    return x


@pytest.fixture(scope="session")
def spindle_signal():
    """Five minutes of pink noise (15 uV RMS) at 100 Hz with 20 strong 13 Hz spindles."""
    sf = 100.0
    rng = np.random.default_rng(7)
    onsets = 5.0 + 14.0 * np.arange(20) + rng.uniform(0.0, 3.0, 20)
    durations = rng.uniform(1.2, 1.6, 20)
    background = pink_noise(round(300 * sf), sf, rng, rms=15.0)
    signal = insert_spindles(background, sf, onsets, durations)
    return signal, sf, make_events(onsets, onsets + durations)
