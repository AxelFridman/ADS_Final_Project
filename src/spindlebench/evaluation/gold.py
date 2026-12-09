"""Gold standards built from DREAMS expert scorings, and the region they are valid in."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from spindlebench.detectors.consensus import consensus_events
from spindlebench.events import clip_to_window, restrict_to_mask
from spindlebench.recording import Recording
from spindlebench.staging import NREM

EXPERT_GROUP_THRESHOLD = 0.25
GOLD_KINDS = ("union", "intersection", "expert1", "expert2")
DEFAULT_GOLD = "union"


@dataclass(frozen=True)
class EvaluationTarget:
    """Gold events of one recording and the samples in which detections are compared."""

    recording_id: str
    kind: str
    events: pd.DataFrame
    mask: np.ndarray
    window: tuple[float, float]
    sf: float
    raters: tuple[str, ...]
    excluded: int

    @property
    def minutes(self) -> float:
        return float(self.mask.sum() / self.sf / 60.0)

    def restrict(self, detections: pd.DataFrame) -> pd.DataFrame:
        """Detections that count for this target (at least half inside its mask)."""
        return restrict_to_mask(detections, self.mask, self.sf)


def raters_for(recording: Recording, kind: str) -> tuple[str, ...]:
    available = tuple(name for name in ("expert1", "expert2") if name in recording.annotations)
    if kind in ("union", "intersection"):
        return available
    if kind in ("expert1", "expert2"):
        return (kind,) if kind in available else ()
    raise ValueError(f"unknown gold standard {kind!r}; choose from {GOLD_KINDS}")


def common_window(recording: Recording, raters: Iterable[str]) -> tuple[float, float]:
    """The span every rater scored (expert 1 stopped after ~1000 s in every DREAMS excerpt)."""
    windows = recording.meta.get("scored_windows", {})
    spans = [windows.get(name, (0.0, recording.duration)) for name in raters]
    return max(span[0] for span in spans), min(span[1] for span in spans)


def gold_standard(
    recording: Recording,
    kind: str = DEFAULT_GOLD,
    stages: str | Iterable[str] | None = NREM,
    window: tuple[float, float] | None = None,
) -> EvaluationTarget | None:
    """Gold events of `kind` within the common scored window, restricted to `stages`.

    ``union`` is Warby's expert group consensus at T = 0.25 (with two raters, any rater);
    ``intersection`` needs every rater. With a single rater both reduce to that rater.
    Returns None when the requested rater did not score this recording.
    """
    raters = raters_for(recording, kind)
    if not raters:
        return None
    window = window or common_window(recording, raters)
    tables = [clip_to_window(recording.annotations[name], *window) for name in raters]
    n, sf = recording.n_samples, recording.sf
    if kind in ("expert1", "expert2"):
        events = tables[0]
    else:
        threshold = EXPERT_GROUP_THRESHOLD if kind == "union" else 1.0 - 1.0 / (2 * len(raters))
        events = consensus_events(tables, n, sf, threshold)
    times = np.arange(n) / sf
    mask = (times >= window[0]) & (times < window[1]) & recording.stage_mask(stages)
    kept = restrict_to_mask(events, mask, sf)
    return EvaluationTarget(
        recording_id=recording.id,
        kind=kind,
        events=kept,
        mask=mask,
        window=window,
        sf=sf,
        raters=raters,
        excluded=len(events) - len(kept),
    )


def gold_standards(
    recordings: Iterable[Recording],
    kind: str = DEFAULT_GOLD,
    stages: str | Iterable[str] | None = NREM,
) -> dict[str, EvaluationTarget]:
    targets = {}
    for recording in recordings:
        target = gold_standard(recording, kind, stages)
        if target is not None:
            targets[recording.id] = target
    return targets
