"""Signal-processing primitives shared by the detectors, features and simulation."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy import signal as sps
from scipy.fft import next_fast_len
from scipy.integrate import trapezoid
from scipy.ndimage import uniform_filter1d

FilterMethod = Literal["fir", "iir"]


def window_samples(sf: float, seconds: float) -> int:
    return max(1, round(seconds * sf))


def bandpass(
    x: np.ndarray,
    sf: float,
    low: float | None,
    high: float | None,
    method: FilterMethod = "fir",
    order: int = 4,
    transition: float | str = "auto",
) -> np.ndarray:
    """Zero-phase band-pass (or low/high-pass when one edge is None) filter."""
    x = np.asarray(x, dtype=float)
    if method == "fir":
        from mne.filter import filter_data

        return filter_data(
            x,
            sf,
            low,
            high,
            l_trans_bandwidth=transition,
            h_trans_bandwidth=transition,
            method="fir",
            fir_design="firwin",
            verbose="error",
        )
    if method == "iir":
        nyquist = sf / 2.0
        if low is not None and high is not None:
            sos = sps.butter(order, [low / nyquist, high / nyquist], btype="bandpass", output="sos")
        elif low is not None:
            sos = sps.butter(order, low / nyquist, btype="highpass", output="sos")
        elif high is not None:
            sos = sps.butter(order, high / nyquist, btype="lowpass", output="sos")
        else:
            return x.copy()
        return sps.sosfiltfilt(sos, x)
    raise ValueError(f"unknown filter method {method!r}")


def moving_average(x: np.ndarray, sf: float, window: float) -> np.ndarray:
    """Centred moving average over a window of `window` seconds."""
    return uniform_filter1d(np.asarray(x, dtype=float), window_samples(sf, window), mode="reflect")


def moving_rms(x: np.ndarray, sf: float, window: float) -> np.ndarray:
    """Centred moving root-mean-square over a window of `window` seconds."""
    power = moving_average(np.square(np.asarray(x, dtype=float)), sf, window)
    return np.sqrt(np.clip(power, 0.0, None))


def hilbert_envelope(x: np.ndarray) -> np.ndarray:
    """Amplitude envelope; the FFT is zero-padded to a fast length, which matters for long nights."""
    x = np.asarray(x, dtype=float)
    padded = sps.hilbert(x, N=next_fast_len(x.size))
    return np.abs(padded[: x.size])


def moving_correlation(x: np.ndarray, y: np.ndarray, sf: float, window: float) -> np.ndarray:
    """Centred moving Pearson correlation between two signals."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = window_samples(sf, window)
    mx = uniform_filter1d(x, n, mode="reflect")
    my = uniform_filter1d(y, n, mode="reflect")
    cov = uniform_filter1d(x * y, n, mode="reflect") - mx * my
    vx = uniform_filter1d(x * x, n, mode="reflect") - mx * mx
    vy = uniform_filter1d(y * y, n, mode="reflect") - my * my
    denominator = np.sqrt(np.clip(vx, 0.0, None) * np.clip(vy, 0.0, None))
    r = np.divide(cov, denominator, out=np.zeros_like(cov), where=denominator > 1e-12)
    return np.clip(r, -1.0, 1.0)


def masked_mean_std(x: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float]:
    values = np.asarray(x, dtype=float)
    if mask is not None:
        values = values[np.asarray(mask, dtype=bool)]
    if values.size == 0:
        raise ValueError("no samples available to estimate statistics")
    return float(values.mean()), float(values.std())


def zscore(x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Standardise x with mean and SD estimated on the masked samples only."""
    mean, std = masked_mean_std(x, mask)
    return (np.asarray(x, dtype=float) - mean) / (std if std > 0 else 1.0)


def resample(x: np.ndarray, sf_in: float, sf_out: float) -> np.ndarray:
    """Polyphase resampling between (near-)integer-ratio sampling rates."""
    if np.isclose(sf_in, sf_out):
        return np.asarray(x, dtype=float).copy()
    from fractions import Fraction

    ratio = Fraction(sf_out / sf_in).limit_denominator(1000)
    return sps.resample_poly(np.asarray(x, dtype=float), ratio.numerator, ratio.denominator)


def median_bias(n: int) -> float:
    """Expected median over mean of n chi-square(2) periodogram values (as in scipy.signal.welch)."""
    k = np.arange(1, (n - 1) // 2 + 1)
    return 1.0 + float(np.sum(1.0 / (2 * k + 1) - 1.0 / (2 * k)))


def welch_psd(
    x: np.ndarray,
    sf: float,
    segment: float = 4.0,
    mask: np.ndarray | None = None,
    average: str = "mean",
) -> tuple[np.ndarray, np.ndarray]:
    """Welch power spectral density (uV^2/Hz); with a mask, only fully-masked segments count.

    ``average="median"`` combines segments by their median, which resists artifacts.
    """
    if average not in ("mean", "median"):
        raise ValueError("average must be 'mean' or 'median'")
    x = np.asarray(x, dtype=float)
    nperseg = window_samples(sf, segment)
    if mask is None:
        return sps.welch(x, sf, nperseg=min(nperseg, x.size), detrend="linear", average=average)
    mask = np.asarray(mask, dtype=bool)
    starts = np.arange(0, x.size - nperseg + 1, nperseg // 2)
    usable = [s for s in starts if mask[s : s + nperseg].all()]
    if not usable:
        raise ValueError("no fully masked segment of the requested length")
    window = sps.get_window("hann", nperseg)
    scale = 1.0 / (sf * np.square(window).sum())
    spectra = []
    for s in usable:
        segment_values = sps.detrend(x[s : s + nperseg])
        spectrum = np.abs(np.fft.rfft(segment_values * window)) ** 2 * scale
        spectrum[1:-1] *= 2.0
        spectra.append(spectrum)
    freqs = np.fft.rfftfreq(nperseg, 1.0 / sf)
    if average == "median":
        return freqs, np.median(spectra, axis=0) / median_bias(len(spectra))
    return freqs, np.mean(spectra, axis=0)


def band_power(freqs: np.ndarray, psd: np.ndarray, band: tuple[float, float]) -> float:
    selected = (freqs >= band[0]) & (freqs <= band[1])
    return float(trapezoid(psd[selected], freqs[selected]))
