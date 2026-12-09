"""Envelope detector with separate detection and boundary thresholds (Andrillon 2011, Nir 2011)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from spindlebench.detectors.base import Detector, events_from_bounds, peak_columns, runs_containing
from spindlebench.dsp import FilterMethod, bandpass, hilbert_envelope


@dataclass(frozen=True)
class DualThresholdDetector(Detector):
    """Hilbert envelope of the band-passed signal, Gaussian-smoothed, thresholded twice.

    An event needs the envelope above ``mean + detect_k * SD``; its boundaries extend while
    the envelope stays above ``mean + edge_k * SD``. Statistics use baseline samples only.
    """

    band: tuple[float, float] = (11.0, 16.0)
    detect_k: float = 3.0
    edge_k: float = 0.5
    smooth_sigma: float = 0.04
    duration: tuple[float, float] = (0.5, 2.0)
    merge_gap: float | None = None
    filter_method: FilterMethod = "fir"
    filter_order: int = 4

    family: ClassVar[str] = "dual_threshold"
    threshold_fields: ClassVar[tuple[str, ...]] = ("detect_k",)

    def envelope(self, signal: np.ndarray, sf: float) -> np.ndarray:
        sigma = bandpass(signal, sf, *self.band, method=self.filter_method, order=self.filter_order)
        envelope = hilbert_envelope(sigma)
        if self.smooth_sigma:
            envelope = gaussian_filter1d(envelope, self.smooth_sigma * sf, mode="reflect")
        return envelope

    def _detect(self, signal: np.ndarray, sf: float, baseline: np.ndarray) -> pd.DataFrame:
        envelope = self.envelope(signal, sf)
        values = envelope[baseline]
        mean, sd = float(values.mean()), float(values.std())
        detect = mean + self.detect_k * sd
        edge = mean + min(self.edge_k, self.detect_k) * sd
        starts, ends = runs_containing(envelope > edge, envelope > detect)
        columns = peak_columns(starts, ends, envelope, sf, detect)
        return events_from_bounds(starts, ends, sf, self.duration, self.merge_gap, **columns)
