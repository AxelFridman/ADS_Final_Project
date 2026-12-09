"""Moving-RMS threshold detector after Mölle et al. (2002)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Literal

import numpy as np
import pandas as pd

from spindlebench.detectors.base import Detector, events_from_bounds, peak_columns, runs
from spindlebench.dsp import FilterMethod, bandpass, moving_average, moving_rms

ThresholdRule = Literal["rms_mean_sd", "signal_sd"]


@dataclass(frozen=True)
class RMSDetector(Detector):
    """Band-pass, moving RMS, optional smoothing, one amplitude threshold, duration limits.

    The threshold is ``mean + k * SD`` of the (smoothed) RMS (``rms_mean_sd``: the pilot and
    Wonambi's reading of Mölle) or ``k * SD`` of the band-passed signal (``signal_sd``: Warby's
    reading of the 2002 paper). Statistics use baseline samples only.
    """

    band: tuple[float, float] = (11.0, 16.0)
    k: float = 1.5
    rule: ThresholdRule = "rms_mean_sd"
    rms_window: float = 0.2
    smooth_window: float | None = 0.2
    duration: tuple[float, float] = (0.5, 2.0)
    filter_method: FilterMethod = "fir"

    family: ClassVar[str] = "rms"
    threshold_fields: ClassVar[tuple[str, ...]] = ("k",)

    def envelope(self, signal: np.ndarray, sf: float) -> tuple[np.ndarray, np.ndarray]:
        sigma = bandpass(signal, sf, *self.band, method=self.filter_method)
        rms = moving_rms(sigma, sf, self.rms_window)
        if self.smooth_window:
            rms = moving_average(rms, sf, self.smooth_window)
        return sigma, rms

    def threshold(self, sigma: np.ndarray, rms: np.ndarray, baseline: np.ndarray) -> float:
        if self.rule == "rms_mean_sd":
            values = rms[baseline]
            return float(values.mean() + self.k * values.std())
        if self.rule == "signal_sd":
            return float(self.k * sigma[baseline].std())
        raise ValueError(f"unknown threshold rule {self.rule!r}")

    def _detect(self, signal: np.ndarray, sf: float, baseline: np.ndarray) -> pd.DataFrame:
        sigma, rms = self.envelope(signal, sf)
        threshold = self.threshold(sigma, rms, baseline)
        starts, ends = runs(rms > threshold)
        columns = peak_columns(starts, ends, rms, sf, threshold)
        return events_from_bounds(starts, ends, sf, self.duration, **columns)
