"""A single-channel EEG recording with its hypnogram and event annotations."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from spindlebench.events import clip_to_window, shift
from spindlebench.staging import Hypnogram


@dataclass
class Recording:
    """Signal in microvolts sampled at `sf` Hz; annotations are event tables keyed by source."""

    id: str
    signal: np.ndarray
    sf: float
    channel: str
    hypnogram: Hypnogram | None = None
    annotations: dict[str, pd.DataFrame] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.signal = np.asarray(self.signal, dtype=float).ravel()
        if self.sf <= 0:
            raise ValueError("sampling frequency must be positive")

    @property
    def n_samples(self) -> int:
        return int(self.signal.size)

    @property
    def duration(self) -> float:
        return self.n_samples / self.sf

    @property
    def times(self) -> np.ndarray:
        return np.arange(self.n_samples) / self.sf

    def stage_mask(self, stages: str | Iterable[str] | None) -> np.ndarray:
        """Samples scored as any of `stages`; None or a missing hypnogram selects everything."""
        if stages is None or self.hypnogram is None:
            return np.ones(self.n_samples, dtype=bool)
        return self.hypnogram.stage_mask(stages, self.n_samples, self.sf)

    def stage_minutes(self, stages: str | Iterable[str]) -> float:
        if self.hypnogram is None:
            return self.duration / 60.0
        return float(self.stage_mask(stages).sum() / self.sf / 60.0)

    def segment(self, tmin: float, tmax: float) -> Recording:
        """Copy restricted to [tmin, tmax) seconds, with times re-referenced to tmin."""
        i0 = round(max(tmin, 0.0) * self.sf)
        i1 = round(min(tmax, self.duration) * self.sf)
        annotations = {
            name: shift(clip_to_window(events, tmin, tmax), -tmin)
            for name, events in self.annotations.items()
        }
        hypnogram = self.hypnogram.crop(tmin, tmax) if self.hypnogram is not None else None
        return replace(
            self,
            signal=self.signal[i0:i1].copy(),
            hypnogram=hypnogram,
            annotations=annotations,
            meta={**self.meta, "segment": (tmin, tmax)},
        )
