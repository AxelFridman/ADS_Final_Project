"""A7 spindle detector (Lacourse et al., 2019), ported from the authors' MATLAB release.

The reference implementation (github.com/swarby/A7_LacourseSpindleDetector, GPL-3.0) defines
four features on 0.3 s windows stepped by 0.1 s. This port keeps its filter, PSD normalisation,
baseline z-scoring (30 s of valid N2 windows, values inside the global 10th-90th percentiles,
sample SD), window-to-sample averaging and boundary rule, and is checked against the example
detections shipped with the reference code. It differs only in the last 0.2 s of a recording,
where the reference averages in partial windows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal as sps

from spindlebench.detectors.base import Detector, events_from_bounds, runs_containing
from spindlebench.dsp import resample
from spindlebench.events import empty_events
from spindlebench.staging import N2

STANDARD_SF = 100.0
FEATURES = ("abs_sigma_power", "rel_sigma_power", "sigma_cov", "sigma_corr")
CHUNK = 32768


def butter_sigma(x: np.ndarray, sf: float, low: float, high: float, order: int) -> np.ndarray:
    """Order-`order` zero-phase Butterworth high-pass then low-pass, as in the reference code."""
    sos_high = sps.butter(order, low, btype="highpass", fs=sf, output="sos")
    sos_low = sps.butter(order, high, btype="lowpass", fs=sf, output="sos")
    padlen = min(3 * order, x.size - 1)
    return sps.sosfiltfilt(sos_low, sps.sosfiltfilt(sos_high, x, padlen=padlen), padlen=padlen)


def nearest_bin(freqs: np.ndarray, target: float) -> int:
    """Index of the bin nearest to `target`; ties go to the higher bin (findFreqIndex.m)."""
    index = min(int(np.searchsorted(freqs, target, side="left")), freqs.size - 1)
    if index > 0 and abs(freqs[index - 1] - target) < abs(freqs[index] - target):
        index -= 1
    return index


def window_view(x: np.ndarray, length: int, step: int, count: int) -> np.ndarray:
    return sliding_window_view(x, length)[::step][:count]


def windows_to_samples(values: np.ndarray, step: int, length: int, n_samples: int) -> np.ndarray:
    """Average, for every sample, the values of the windows covering it; gaps take the last value."""
    count = values.size
    samples = np.arange(n_samples)
    total = np.zeros(n_samples)
    hits = np.zeros(n_samples)
    for lag in range(-(-length // step)):
        window = samples // step - lag
        covered = (window >= 0) & (window < count)
        covered[covered] &= samples[covered] < window[covered] * step + length
        index = np.flatnonzero(covered)
        picked = values[window[index]]
        usable = ~np.isnan(picked)
        total[index[usable]] += picked[usable]
        hits[index[usable]] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        result = np.where(hits > 0, total / np.maximum(hits, 1), np.nan)
    return fill_forward(result)


def fill_forward(x: np.ndarray) -> np.ndarray:
    missing = np.isnan(x)
    if not missing.any() or missing.all():
        return x
    index = np.where(missing, 0, np.arange(x.size))
    np.maximum.accumulate(index, out=index)
    filled = x[index]
    first = np.flatnonzero(~missing)[0]
    filled[:first] = x[first]
    return filled


def baseline_blocks(
    n_windows: int, available: np.ndarray, n_baseline: int
) -> tuple[np.ndarray, np.ndarray]:
    """Positions [first, last) in `available` of the baseline of every window.

    The baseline holds `n_baseline` consecutive available windows centred on the first
    available window at or after the current one, shifted inwards at the edges.
    """
    n = min(n_baseline, available.size)
    position = np.searchsorted(available, np.arange(n_windows), side="left")
    position = np.minimum(position, available.size - 1)
    first = np.clip(position + 1 - math.ceil((n - 1) / 2), 0, available.size - n)
    return first, first + n


def baseline_zscore(
    values: np.ndarray,
    valid: np.ndarray,
    n_baseline: int,
    percentiles: tuple[float, float] = (10.0, 90.0),
) -> np.ndarray:
    """z-score every window against its local baseline of valid windows (a7subRelSigPow.m).

    A window without any power, such as one inside a flat dropout, has an undefined value.
    Like MATLAB's prctile, the percentiles skip it; the trimmed baseline statistics leave it
    out, and its own z-score stays undefined instead of undefining every other window.
    """
    available = np.flatnonzero(valid)
    sequence = values[available]
    if np.isnan(sequence).all():
        return np.full(values.size, np.nan)
    low, high = np.nanpercentile(sequence, percentiles, method="hazen")
    inside = (sequence >= low) & (sequence <= high)
    centre = float(sequence[inside].mean()) if inside.any() else 0.0
    centred = np.where(inside, sequence - centre, 0.0)
    c0 = np.concatenate(([0], np.cumsum(inside)))
    c1 = np.concatenate(([0.0], np.cumsum(centred)))
    c2 = np.concatenate(([0.0], np.cumsum(centred * centred)))
    first, last = baseline_blocks(values.size, available, n_baseline)
    count = c0[last] - c0[first]
    s1 = c1[last] - c1[first]
    s2 = c2[last] - c2[first]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / count
        variance = (s2 - s1 * mean) / (count - 1)
        sd = np.sqrt(np.clip(variance, 0.0, None))
        mean = np.where(np.isfinite(mean), mean + centre, 0.0)
        sd = np.where(np.isfinite(sd), sd, 0.0)
        return (values - mean) / sd


@dataclass(frozen=True)
class A7Features:
    """Per-sample A7 features (signal at `sf`) and the spectral-context flag."""

    abs_sigma_power: np.ndarray
    rel_sigma_power: np.ndarray
    sigma_cov: np.ndarray
    sigma_corr: np.ndarray
    slow_ratio: np.ndarray
    in_context: np.ndarray
    sf: float

    def frame(self) -> pd.DataFrame:
        columns = {name: getattr(self, name) for name in (*FEATURES, "slow_ratio", "in_context")}
        frame = pd.DataFrame(columns)
        frame.insert(0, "time", np.arange(len(frame)) / self.sf)
        return frame


@dataclass(frozen=True)
class A7Detector(Detector):
    """Four-feature sigma detector with baseline-normalised power and covariance."""

    abs_sigma_power: float = 1.25
    rel_sigma_power: float = 1.6
    sigma_cov: float = 1.3
    sigma_corr: float = 0.69
    duration: tuple[float, float] = (0.3, 2.5)
    context: bool = False
    slow_ratio: float = 0.9
    sigma_band: tuple[float, float] = (11.0, 16.0)
    total_band: tuple[float, float] = (4.5, 30.0)
    slow_band: tuple[float, float] = (0.5, 8.0)
    fast_band: tuple[float, float] = (16.0, 30.0)
    filter_order: int = 20
    window: float = 0.3
    step: float = 0.1
    zero_pad: float = 2.0
    baseline_length: float = 30.0
    trim_percentiles: tuple[float, float] = (10.0, 90.0)
    stages: tuple[str, ...] | None = (N2,)

    family: ClassVar[str] = "a7"
    threshold_fields: ClassVar[tuple[str, ...]] = FEATURES
    capped_fields: ClassVar[tuple[str, ...]] = ("sigma_corr",)

    @property
    def baseline_stages(self) -> tuple[str, ...] | None:
        return self.stages

    def features(self, signal: np.ndarray, sf: float, baseline: np.ndarray) -> A7Features:
        x = np.asarray(signal, dtype=float)
        n = x.size
        length = round(self.window * sf)
        step = round(self.step * sf)
        if n < length:
            raise ValueError("signal is shorter than one A7 window")
        count = (n - length) // step + 1
        n_baseline = (round(self.baseline_length * sf) - length) // step + 1

        sigma = butter_sigma(x, sf, *self.sigma_band, self.filter_order)
        raw_windows = window_view(x, length, step, count)
        sigma_windows = window_view(sigma, length, step, count)
        bands = self._band_powers(raw_windows, sf, length)

        invalid = np.concatenate(([0], np.cumsum(~np.asarray(baseline, dtype=bool))))
        starts = np.arange(count) * step
        valid = invalid[starts + length] - invalid[starts] == 0

        abs_power = np.empty(count)
        covariance = np.empty(count)
        correlation = np.empty(count)
        for i in range(0, count, CHUNK):
            raw = raw_windows[i : i + CHUNK]
            sig = sigma_windows[i : i + CHUNK]
            abs_power[i : i + CHUNK] = np.mean(sig * sig, axis=1)
            raw_c = raw - raw.mean(axis=1, keepdims=True)
            sig_c = sig - sig.mean(axis=1, keepdims=True)
            cross = np.sum(raw_c * sig_c, axis=1)
            norm = np.sqrt(np.sum(raw_c * raw_c, axis=1) * np.sum(sig_c * sig_c, axis=1))
            covariance[i : i + CHUNK] = cross / (length - 1)
            with np.errstate(invalid="ignore", divide="ignore"):
                correlation[i : i + CHUNK] = cross / norm

        with np.errstate(divide="ignore", invalid="ignore"):
            relative = np.log10(bands["sigma"] / bands["total"])
        rel_z = baseline_zscore(relative, valid, n_baseline, self.trim_percentiles)
        cov_log = np.log10(np.clip(covariance, 0.0, None) + 1.0)
        cov_z = baseline_zscore(cov_log, valid, n_baseline, self.trim_percentiles)
        slow = self._slow_ratio(bands["slow"], bands["fast"], n_baseline)

        def to_samples(values: np.ndarray) -> np.ndarray:
            return windows_to_samples(values, step, length, n)

        return A7Features(
            abs_sigma_power=np.log10(to_samples(abs_power)),
            rel_sigma_power=to_samples(rel_z),
            sigma_cov=to_samples(cov_z),
            sigma_corr=to_samples(correlation),
            slow_ratio=to_samples(slow),
            in_context=to_samples((slow > self.slow_ratio).astype(float)) > 0,
            sf=sf,
        )

    def _band_powers(self, windows: np.ndarray, sf: float, length: int) -> dict[str, np.ndarray]:
        n_fft = round(self.zero_pad * sf)
        taper = sps.windows.hann(length, sym=True)
        noise_gain = float(np.mean(taper * taper))
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sf)
        bands = {
            "sigma": self.sigma_band,
            "total": self.total_band,
            "slow": self.slow_band,
            "fast": self.fast_band,
        }
        index = {
            name: (nearest_bin(freqs, low), nearest_bin(freqs, high) + 1)
            for name, (low, high) in bands.items()
        }
        out = {name: np.empty(windows.shape[0]) for name in bands}
        for i in range(0, windows.shape[0], CHUNK):
            block = windows[i : i + CHUNK]
            block = (block - block.mean(axis=1, keepdims=True)) * taper
            power = np.abs(np.fft.rfft(block, n=n_fft, axis=1)) ** 2 / n_fft**2
            power[:, 1:] *= 2.0
            power /= noise_gain
            for name, (a, b) in index.items():
                out[name][i : i + CHUNK] = power[:, a:b].sum(axis=1)
        return out

    def _slow_ratio(self, slow: np.ndarray, fast: np.ndarray, n_baseline: int) -> np.ndarray:
        available = np.arange(slow.size)
        first, last = baseline_blocks(slow.size, available, n_baseline)
        c_slow = np.concatenate(([0.0], np.cumsum(slow)))
        c_fast = np.concatenate(([0.0], np.cumsum(fast)))
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = (c_slow[last] - c_slow[first]) / (c_fast[last] - c_fast[first])
        return np.log10(np.clip(ratio, 0.0, None) + 1.0)

    def _detect(self, signal: np.ndarray, sf: float, baseline: np.ndarray) -> pd.DataFrame:
        if not np.isclose(sf, STANDARD_SF):
            n_out = round(signal.size * STANDARD_SF / sf)
            source = np.minimum(
                (np.arange(n_out) * sf / STANDARD_SF).astype(np.int64), signal.size - 1
            )
            signal = resample(signal, sf, STANDARD_SF)[:n_out]
            baseline = baseline[source][: signal.size]
            sf = STANDARD_SF
        if signal.size < round(self.window * sf):
            return empty_events()
        features = self.features(signal, sf, baseline)
        above = {name: getattr(features, name) > getattr(self, name) for name in FEATURES}
        seeds = above["abs_sigma_power"] & above["rel_sigma_power"]
        seeds &= above["sigma_cov"] & above["sigma_corr"]
        extent = above["abs_sigma_power"] & above["sigma_cov"]
        starts, ends = runs_containing(extent, seeds)
        if starts.size == 0:
            return empty_events()
        columns = self._event_columns(starts, ends, features, sf)
        events = events_from_bounds(starts, ends, sf, self.duration, **columns)
        if self.context:
            events = events.loc[events["in_context"]].reset_index(drop=True)
        return events

    def _event_columns(
        self, starts: np.ndarray, ends: np.ndarray, features: A7Features, sf: float
    ) -> dict[str, np.ndarray]:
        peaks = np.empty(starts.size)
        columns = {f"max_{name}": np.empty(starts.size) for name in FEATURES}
        context = np.empty(starts.size, dtype=bool)
        for i, (start, end) in enumerate(zip(starts, ends, strict=True)):
            power = features.abs_sigma_power[start:end]
            peaks[i] = (start + int(np.argmax(power))) / sf
            for name in FEATURES:
                columns[f"max_{name}"][i] = np.nanmax(getattr(features, name)[start:end])
            context[i] = bool(features.in_context[start:end].any())
        strength = columns["max_abs_sigma_power"] - self.abs_sigma_power
        return {"peak": peaks, "strength": strength, "in_context": context, **columns}
