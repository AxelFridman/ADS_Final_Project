"""Scoring detector outputs against gold standards, per recording and pooled."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from spindlebench.evaluation.gold import EvaluationTarget
from spindlebench.evaluation.matching import match_events
from spindlebench.evaluation.metrics import (
    DEFAULT_IOU,
    matching_summary,
    sample_scores,
    timing_errors,
)


def score_recording(
    target: EvaluationTarget,
    detections: pd.DataFrame,
    threshold: float = DEFAULT_IOU,
    by_sample: bool = True,
) -> dict[str, float]:
    """All agreement scores of one detection table against one target."""
    detected = target.restrict(detections)
    matching = match_events(target.events, detected, threshold)
    row = {
        "recording": target.recording_id,
        "gold": target.kind,
        "minutes": target.minutes,
        **matching_summary(matching),
        **timing_errors(matching, target.events, detected),
        "gold_density": len(target.events) / target.minutes if target.minutes else np.nan,
        "detected_density": len(detected) / target.minutes if target.minutes else np.nan,
    }
    if by_sample:
        n_samples = target.mask.size
        row.update(sample_scores(target.events, detected, n_samples, target.sf, target.mask))
    return row


def score_detector(
    targets: Mapping[str, EvaluationTarget],
    detections: Mapping[str, pd.DataFrame],
    threshold: float = DEFAULT_IOU,
    by_sample: bool = True,
) -> pd.DataFrame:
    """One row per recording that has both a target and detections."""
    rows = [
        score_recording(target, detections[name], threshold, by_sample)
        for name, target in targets.items()
        if name in detections
    ]
    return pd.DataFrame(rows)


def score_many(
    targets: Mapping[str, EvaluationTarget],
    detections: Mapping[str, Mapping[str, pd.DataFrame]],
    threshold: float = DEFAULT_IOU,
    by_sample: bool = True,
) -> pd.DataFrame:
    """Stack `score_detector` over several detectors keyed by name."""
    frames = []
    for name, tables in detections.items():
        frame = score_detector(targets, tables, threshold, by_sample)
        frame.insert(0, "detector", name)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def pairwise_agreement(
    tables: Mapping[str, pd.DataFrame],
    threshold: float = DEFAULT_IOU,
    names: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Symmetric matrix of by-event F1 between every pair of event tables (Warby's Table 1)."""
    names = list(names) if names is not None else list(tables)
    matrix = pd.DataFrame(np.nan, index=names, columns=names)
    for i, a in enumerate(names):
        matrix.loc[a, a] = 1.0
        for b in names[i + 1 :]:
            f1 = match_events(tables[a], tables[b], threshold).f1
            matrix.loc[a, b] = matrix.loc[b, a] = f1
    return matrix


def pooled_pairwise_agreement(
    tables_by_recording: Mapping[str, Mapping[str, pd.DataFrame]],
    threshold: float = DEFAULT_IOU,
) -> pd.DataFrame:
    """Pairwise by-event F1 with TP and event counts summed over recordings."""
    names: list[str] = []
    for tables in tables_by_recording.values():
        names.extend(name for name in tables if name not in names)
    tp = pd.DataFrame(0.0, index=names, columns=names)
    totals = pd.DataFrame(0.0, index=names, columns=names)
    for tables in tables_by_recording.values():
        present = [name for name in names if name in tables]
        for i, a in enumerate(present):
            for b in present[i + 1 :]:
                matching = match_events(tables[a], tables[b], threshold)
                tp.loc[a, b] += matching.tp
                tp.loc[b, a] += matching.tp
                totals.loc[a, b] += matching.n_gold + matching.n_detected
                totals.loc[b, a] += matching.n_gold + matching.n_detected
    with np.errstate(invalid="ignore", divide="ignore"):
        matrix = 2 * tp / totals
    for name in names:
        matrix.loc[name, name] = 1.0
    return matrix
