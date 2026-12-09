"""Shared detector interface: ``detect(signal, sf, mask) -> events`` plus run-finding helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, fields, replace
from typing import ClassVar

import numpy as np
import pandas as pd

from spindlebench.events import empty_events, make_events, merge_close_events, restrict_to_mask
from spindlebench.recording import Recording
from spindlebench.staging import NREM


def as_mask(mask: np.ndarray | None, n_samples: int) -> np.ndarray:
    if mask is None:
        return np.ones(n_samples, dtype=bool)
    mask = np.asarray(mask, dtype=bool).ravel()
    if mask.size != n_samples:
        raise ValueError(f"mask has {mask.size} samples, signal has {n_samples}")
    return mask


def runs(flags: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Half-open sample bounds [start, end) of every run of True values."""
    padded = np.concatenate(([0], np.asarray(flags, dtype=np.int8), [0]))
    edges = np.diff(padded)
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


def runs_containing(extent: np.ndarray, seeds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Runs of `extent` that contain at least one `seeds` sample (hysteresis thresholding)."""
    starts, ends = runs(extent)
    cumulative = np.concatenate(([0], np.cumsum(np.asarray(seeds, dtype=np.int64))))
    keep = cumulative[ends] - cumulative[starts] > 0
    return starts[keep], ends[keep]


def peak_columns(
    starts: np.ndarray, ends: np.ndarray, feature: np.ndarray, sf: float, reference: float = 1.0
) -> dict[str, np.ndarray]:
    """Time of the feature maximum inside each event and that maximum relative to `reference`."""
    peaks = np.empty(starts.size)
    strengths = np.empty(starts.size)
    for i, (start, end) in enumerate(zip(starts, ends, strict=True)):
        segment = feature[start:end]
        offset = int(np.argmax(segment))
        peaks[i] = (start + offset) / sf
        strengths[i] = segment[offset] / reference if reference else segment[offset]
    return {"peak": peaks, "strength": strengths}


def events_from_bounds(
    starts: np.ndarray,
    ends: np.ndarray,
    sf: float,
    duration: tuple[float | None, float | None] = (None, None),
    merge_gap: float | None = None,
    **columns: np.ndarray,
) -> pd.DataFrame:
    """Event table from sample bounds, optionally merging close events, then duration-filtered."""
    if starts.size == 0:
        return empty_events()
    events = make_events(starts / sf, ends / sf, **columns)
    if merge_gap:
        merged = merge_close_events(events, merge_gap)
        if len(merged) < len(events):
            events = _carry_columns(merged, events)
    shortest, longest = duration
    keep = np.ones(len(events), dtype=bool)
    if shortest is not None:
        keep &= events["duration"].to_numpy() >= shortest - 1e-9
    if longest is not None:
        keep &= events["duration"].to_numpy() <= longest + 1e-9
    return events.loc[keep].reset_index(drop=True)


def _carry_columns(merged: pd.DataFrame, original: pd.DataFrame) -> pd.DataFrame:
    """After merging, keep the peak and strength of the strongest constituent event."""
    if "strength" not in original.columns:
        return merged
    group = np.searchsorted(merged["start"].to_numpy(), original["start"].to_numpy(), "right") - 1
    best = original.assign(group=group).sort_values("strength").groupby("group").tail(1)
    best = best.set_index("group").sort_index()
    extra = {column: best[column].to_numpy() for column in ("peak", "strength")}
    return make_events(merged["start"], merged["end"], **extra)


@dataclass(frozen=True)
class Detector(ABC):
    """A spindle detector configured by its dataclass fields.

    ``mask`` marks where detections may occur (events need half their samples inside it);
    ``baseline`` marks the samples used for amplitude statistics and defaults to ``mask``.
    """

    family: ClassVar[str] = "detector"
    threshold_fields: ClassVar[tuple[str, ...]] = ()
    capped_fields: ClassVar[tuple[str, ...]] = ()

    @property
    def baseline_stages(self) -> tuple[str, ...] | None:
        """Stages a detector insists on for its statistics; None follows the analysis mask."""
        return None

    @abstractmethod
    def _detect(self, signal: np.ndarray, sf: float, baseline: np.ndarray) -> pd.DataFrame:
        """Detect on the whole signal; statistics come from `baseline` samples only."""

    def detect(
        self,
        signal: np.ndarray,
        sf: float,
        mask: np.ndarray | None = None,
        baseline: np.ndarray | None = None,
        min_fraction: float = 0.5,
    ) -> pd.DataFrame:
        signal = np.asarray(signal, dtype=float).ravel()
        mask = as_mask(mask, signal.size)
        baseline = mask if baseline is None else as_mask(baseline, signal.size)
        if not baseline.any() or not mask.any():
            return empty_events()
        events = self._detect(signal, sf, baseline)
        return restrict_to_mask(events, mask, sf, min_fraction)

    def detect_recording(
        self, recording: Recording, stages: str | Iterable[str] | None = NREM
    ) -> pd.DataFrame:
        mask = recording.stage_mask(stages)
        own = self.baseline_stages
        baseline = recording.stage_mask(own) if own is not None else mask
        return self.detect(recording.signal, recording.sf, mask, baseline)

    def params(self) -> dict[str, object]:
        return {field.name: getattr(self, field.name) for field in fields(self)}

    def scaled(self, factor: float) -> Detector:
        """Copy with every detection threshold multiplied by `factor` (correlations stay below 1)."""
        changes = {}
        for name in self.threshold_fields:
            value = getattr(self, name)
            if value is None:
                continue
            new = value * factor
            if name in self.capped_fields:
                new = min(new, 0.99)
            changes[name] = new
        return replace(self, **changes)
