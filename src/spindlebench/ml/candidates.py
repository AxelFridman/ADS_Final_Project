"""Candidate events proposed by several detectors, with a vote column per detector."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from spindlebench.events import make_events


def vote_column(name: str) -> str:
    return f"vote_{name}"


def _empty(names: Iterable[str]) -> pd.DataFrame:
    votes = {vote_column(name): np.zeros(0, dtype=int) for name in names}
    return make_events([], [], union_start=[], union_end=[], n_votes=np.zeros(0, int), **votes)


def overlaps_any(events: pd.DataFrame, others: pd.DataFrame) -> np.ndarray:
    """True for every event that shares any time with at least one of `others`."""
    if len(events) == 0 or len(others) == 0:
        return np.zeros(len(events), dtype=bool)
    order = np.argsort(others["start"].to_numpy(), kind="stable")
    starts = others["start"].to_numpy()[order]
    reach = np.maximum.accumulate(others["end"].to_numpy()[order])
    before_end = np.searchsorted(starts, events["end"].to_numpy(), side="left")
    latest = reach[np.maximum(before_end - 1, 0)]
    return (before_end > 0) & (latest > events["start"].to_numpy())


def overlap_votes(events: pd.DataFrame, detections: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """0/1 per detector: does that detector have an event overlapping each row of `events`?"""
    votes = {
        vote_column(name): overlaps_any(events, others).astype(int)
        for name, others in detections.items()
    }
    frame = pd.DataFrame(votes, index=events.index)
    frame["n_votes"] = frame.sum(axis=1).astype(int) if votes else 0
    return frame


def build_candidates(detections: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Merge overlapping detections from all detectors into candidates.

    Each candidate spans the median onset and offset of its member detections (the union
    extent is kept as ``union_start``/``union_end``) and records a 0/1 vote per detector.
    """
    names = list(detections)
    frames = [
        events[["start", "end"]].assign(detector=name)
        for name, events in detections.items()
        if len(events)
    ]
    if not frames:
        return _empty(names)
    members = pd.concat(frames, ignore_index=True).sort_values("start", kind="stable")
    starts = members["start"].to_numpy()
    reach = np.maximum.accumulate(members["end"].to_numpy())
    cluster = np.concatenate(([0], np.cumsum(starts[1:] >= reach[:-1])))
    members = members.assign(cluster=cluster)
    grouped = members.groupby("cluster", sort=True)
    votes = (
        pd.crosstab(members["cluster"], members["detector"])
        .clip(upper=1)
        .reindex(columns=names, fill_value=0)
    )
    columns = {vote_column(name): votes[name].to_numpy(dtype=int) for name in names}
    return make_events(
        grouped["start"].median().to_numpy(),
        grouped["end"].median().to_numpy(),
        union_start=grouped["start"].min().to_numpy(),
        union_end=grouped["end"].max().to_numpy(),
        n_votes=votes.sum(axis=1).to_numpy(dtype=int),
        **columns,
    )


def detector_candidates(detections: Mapping[str, pd.DataFrame], base: str) -> pd.DataFrame:
    """The `base` detector's own events as candidates, with every detector's overlap vote."""
    events = detections[base]
    if len(events) == 0:
        return _empty(detections)
    votes = overlap_votes(events, detections)
    return make_events(
        events["start"].to_numpy(),
        events["end"].to_numpy(),
        union_start=events["start"].to_numpy(),
        union_end=events["end"].to_numpy(),
        **{column: votes[column].to_numpy() for column in votes.columns},
    )


def candidates_for(detections: Mapping[str, pd.DataFrame], base: str | None = None) -> pd.DataFrame:
    """Union candidates when `base` is None, otherwise one detector's events with votes."""
    return build_candidates(detections) if base is None else detector_candidates(detections, base)
