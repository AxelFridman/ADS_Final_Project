"""Warby et al. (2014) group-consensus rule over several scorers or detectors."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd

from spindlebench.detectors.base import Detector, as_mask, events_from_bounds, runs
from spindlebench.events import events_to_mask, restrict_to_mask
from spindlebench.recording import Recording
from spindlebench.staging import NREM


def vote_fraction(event_tables: Sequence[pd.DataFrame], n_samples: int, sf: float) -> np.ndarray:
    """Per-sample fraction of scorers that marked the sample as spindle."""
    if not event_tables:
        raise ValueError("at least one event table is needed")
    votes = np.zeros(n_samples)
    for events in event_tables:
        votes += events_to_mask(events, n_samples, sf)
    return votes / len(event_tables)


def consensus_events(
    event_tables: Sequence[pd.DataFrame],
    n_samples: int,
    sf: float,
    threshold: float = 0.5,
    min_duration: float | None = None,
) -> pd.DataFrame:
    """Events where the mean vote exceeds `threshold` (Warby: 0.25 for experts, 0.5 for detectors)."""
    votes = vote_fraction(event_tables, n_samples, sf)
    starts, ends = runs(votes > threshold)
    peak_votes = np.array([votes[a:b].max() for a, b in zip(starts, ends, strict=True)])
    return events_from_bounds(starts, ends, sf, (min_duration, None), agreement=peak_votes)


@dataclass(frozen=True)
class ConsensusDetector(Detector):
    """Runs its members and keeps samples where more than `threshold` of them agree."""

    members: tuple[Detector, ...] = ()
    threshold: float = 0.5
    min_duration: float | None = None

    family: ClassVar[str] = "consensus"
    threshold_fields: ClassVar[tuple[str, ...]] = ("threshold",)
    capped_fields: ClassVar[tuple[str, ...]] = ("threshold",)

    def _detect(self, signal: np.ndarray, sf: float, baseline: np.ndarray) -> pd.DataFrame:
        tables = [member.detect(signal, sf, baseline=baseline) for member in self.members]
        return consensus_events(tables, signal.size, sf, self.threshold, self.min_duration)

    def combine(self, tables: Sequence[pd.DataFrame], n_samples: int, sf: float) -> pd.DataFrame:
        return consensus_events(tables, n_samples, sf, self.threshold, self.min_duration)

    def detect_recording(
        self, recording: Recording, stages: str | Iterable[str] | None = NREM
    ) -> pd.DataFrame:
        tables = [member.detect_recording(recording, stages) for member in self.members]
        mask = as_mask(recording.stage_mask(stages), recording.n_samples)
        events = self.combine(tables, recording.n_samples, recording.sf)
        return restrict_to_mask(events, mask, recording.sf)
