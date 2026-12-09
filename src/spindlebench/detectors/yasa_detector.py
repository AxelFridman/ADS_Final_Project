"""Thin wrapper around ``yasa.spindles_detect`` (Vallat & Walker, 2021)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd

from spindlebench.detectors.base import Detector
from spindlebench.events import empty_events, make_events
from spindlebench.staging import N1, N2, N3

YASA_COLUMNS = {
    "Amplitude": "amplitude",
    "RMS": "rms",
    "AbsPower": "abs_power",
    "RelPower": "rel_power",
    "Frequency": "frequency",
    "Oscillations": "oscillations",
    "Symmetry": "symmetry",
}


@dataclass(frozen=True)
class YASADetector(Detector):
    """YASA's three-criteria detector with its package defaults.

    By default the statistics and candidate region are YASA's own (N1, N2 and N3, as when a
    hypnogram is passed with ``include=(1, 2, 3)``); ``stages=None`` follows the analysis mask.
    """

    freq_sp: tuple[float, float] = (12.0, 15.0)
    freq_broad: tuple[float, float] = (1.0, 30.0)
    duration: tuple[float, float] = (0.5, 2.0)
    min_distance: float = 500.0
    rel_pow: float | None = 0.2
    corr: float | None = 0.65
    rms: float | None = 1.5
    stages: tuple[str, ...] | None = (N1, N2, N3)

    family: ClassVar[str] = "yasa"
    threshold_fields: ClassVar[tuple[str, ...]] = ("rel_pow", "corr", "rms")
    capped_fields: ClassVar[tuple[str, ...]] = ("rel_pow", "corr")

    @property
    def baseline_stages(self) -> tuple[str, ...] | None:
        return self.stages

    def _detect(self, signal: np.ndarray, sf: float, baseline: np.ndarray) -> pd.DataFrame:
        import yasa

        logging.getLogger("yasa").setLevel(logging.ERROR)
        hypno = np.where(baseline, 2, 0)
        result = yasa.spindles_detect(
            signal,
            sf,
            hypno=hypno,
            include=(2,),
            freq_sp=self.freq_sp,
            freq_broad=self.freq_broad,
            duration=self.duration,
            min_distance=self.min_distance,
            thresh={"rel_pow": self.rel_pow, "corr": self.corr, "rms": self.rms},
            multi_only=False,
            remove_outliers=False,
            verbose=False,
        )
        if result is None:
            return empty_events()
        summary = result.summary()
        extra = {new: summary[old].to_numpy() for old, new in YASA_COLUMNS.items()}
        return make_events(
            summary["Start"].to_numpy(),
            summary["End"].to_numpy(),
            peak=summary["Peak"].to_numpy(),
            **extra,
        )
