"""Hypnograms in AASM labels, with conversions to per-sample masks and YASA codes."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

WAKE, N1, N2, N3, REM = "W", "N1", "N2", "N3", "R"
MOVEMENT, UNKNOWN = "MT", "UNK"
SLEEP_STAGES = (WAKE, N1, N2, N3, REM)
ALL_LABELS = (*SLEEP_STAGES, MOVEMENT, UNKNOWN)
NREM = (N2, N3)

RK_TO_AASM = {
    "W": WAKE,
    "1": N1,
    "2": N2,
    "3": N3,
    "4": N3,
    "R": REM,
    "M": MOVEMENT,
    "?": UNKNOWN,
}

YASA_CODES = {WAKE: 0, N1: 1, N2: 2, N3: 3, REM: 4, MOVEMENT: -1, UNKNOWN: -2}


def _as_stage_set(stages: str | Iterable[str]) -> frozenset[str]:
    selected = frozenset([stages] if isinstance(stages, str) else stages)
    unknown = selected - set(ALL_LABELS)
    if unknown:
        raise ValueError(f"unknown stage labels {sorted(unknown)}")
    return selected


@dataclass(frozen=True)
class Hypnogram:
    """Stage labels for consecutive epochs starting `onset` seconds into the signal."""

    stages: np.ndarray
    epoch_length: float
    onset: float = 0.0

    def __post_init__(self) -> None:
        labels = np.asarray(self.stages, dtype=object)
        invalid = set(labels.tolist()) - set(ALL_LABELS)
        if invalid:
            raise ValueError(f"invalid stage labels {sorted(invalid)}")
        if self.epoch_length <= 0:
            raise ValueError("epoch_length must be positive")
        object.__setattr__(self, "stages", labels)

    @property
    def n_epochs(self) -> int:
        return int(self.stages.size)

    @property
    def duration(self) -> float:
        return self.n_epochs * self.epoch_length

    def epoch_onsets(self) -> np.ndarray:
        return self.onset + np.arange(self.n_epochs) * self.epoch_length

    def per_sample(self, n_samples: int, sf: float) -> np.ndarray:
        """Stage label of every sample; samples outside the hypnogram are UNK."""
        times = np.arange(n_samples) / sf
        index = np.floor((times - self.onset) / self.epoch_length).astype(np.int64)
        labels = np.full(n_samples, UNKNOWN, dtype=object)
        valid = (index >= 0) & (index < self.n_epochs)
        labels[valid] = self.stages[index[valid]]
        return labels

    def stage_mask(self, stages: str | Iterable[str], n_samples: int, sf: float) -> np.ndarray:
        selected = _as_stage_set(stages)
        return np.isin(self.per_sample(n_samples, sf), list(selected))

    def minutes(self, stages: str | Iterable[str]) -> float:
        selected = _as_stage_set(stages)
        return float(np.isin(self.stages, list(selected)).sum() * self.epoch_length / 60.0)

    def summary(self) -> pd.Series:
        """Minutes spent in every label, in canonical order."""
        counts = pd.Series(self.stages).value_counts()
        minutes = counts.reindex(ALL_LABELS, fill_value=0) * self.epoch_length / 60.0
        return minutes.rename("minutes")

    def to_yasa(self, n_samples: int, sf: float) -> np.ndarray:
        """Per-sample integer hypnogram in YASA's convention (0=W ... 4=REM, -1, -2)."""
        labels = self.per_sample(n_samples, sf)
        codes = np.empty(n_samples, dtype=np.int64)
        for label, code in YASA_CODES.items():
            codes[labels == label] = code
        return codes

    def crop(self, tmin: float, tmax: float) -> Hypnogram:
        """Epochs fully inside [tmin, tmax); the new onset is relative to tmin."""
        onsets = self.epoch_onsets()
        keep = (onsets >= tmin - 1e-9) & (onsets + self.epoch_length <= tmax + 1e-9)
        if not keep.any():
            return Hypnogram(np.array([], dtype=object), self.epoch_length, 0.0)
        return Hypnogram(self.stages[keep], self.epoch_length, float(onsets[keep][0] - tmin))

    @classmethod
    def from_rk(cls, labels: Iterable[str], epoch_length: float, onset: float = 0.0) -> Hypnogram:
        """Build from Rechtschaffen & Kales codes (W, 1, 2, 3, 4, R, M, ?)."""
        return cls(
            np.array([RK_TO_AASM[str(label)] for label in labels], dtype=object),
            epoch_length,
            onset,
        )
