"""Background EEG: aperiodic 1/f^beta noise, band-limited rhythms and spectral fitting."""

from __future__ import annotations

import numpy as np

from spindlebench.dsp import welch_psd


def colored_noise(
    n: int,
    sf: float,
    exponent: float,
    rng: np.random.Generator,
    rms: float = 1.0,
    band: tuple[float | None, float | None] = (0.3, None),
) -> np.ndarray:
    """Gaussian noise with power spectrum ~ 1/f^exponent inside `band`, scaled to `rms`."""
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1.0 / sf)
    gain = np.zeros_like(freqs)
    positive = freqs > 0
    gain[positive] = freqs[positive] ** (-exponent / 2.0)
    low, high = band
    if low is not None:
        gain[freqs < low] = 0.0
    if high is not None:
        gain[freqs > high] = 0.0
    x = np.fft.irfft(spectrum * gain, n)
    sd = x.std()
    return x / sd * rms if sd > 0 else x


def band_noise(
    n: int, sf: float, band: tuple[float, float], rng: np.random.Generator, rms: float = 1.0
) -> np.ndarray:
    """Flat-spectrum noise restricted to `band` (e.g. slow oscillations or beta)."""
    return colored_noise(n, sf, 0.0, rng, rms, band)


def fit_aperiodic(
    freqs: np.ndarray,
    psd: np.ndarray,
    fit_range: tuple[float, float] = (2.0, 30.0),
    exclude: tuple[tuple[float, float], ...] = ((8.0, 16.0),),
) -> tuple[float, float]:
    """Exponent and log10 offset of a straight-line fit in log-log space, rhythms excluded."""
    keep = (freqs >= fit_range[0]) & (freqs <= fit_range[1]) & (psd > 0)
    for low, high in exclude:
        keep &= ~((freqs >= low) & (freqs <= high))
    slope, intercept = np.polyfit(np.log10(freqs[keep]), np.log10(psd[keep]), 1)
    return float(-slope), float(intercept)


def aperiodic_from_signal(
    x: np.ndarray, sf: float, mask: np.ndarray | None = None, **kwargs
) -> tuple[float, float]:
    """Fit the aperiodic exponent of a recording's (masked) Welch spectrum."""
    freqs, psd = welch_psd(x, sf, segment=4.0, mask=mask)
    return fit_aperiodic(freqs, psd, **kwargs)
