"""Event tables: one row per spindle with onset and offset in seconds."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

START = "start"
END = "end"
DURATION = "duration"
REQUIRED_COLUMNS = (START, END)


def make_events(starts: Sequence[float], ends: Sequence[float], **columns) -> pd.DataFrame:
    """Build a validated event table sorted by onset; extra keyword arrays become columns."""
    starts = np.asarray(starts, dtype=float).ravel()
    ends = np.asarray(ends, dtype=float).ravel()
    if starts.shape != ends.shape:
        raise ValueError("starts and ends must have the same length")
    if np.any(~np.isfinite(starts)) or np.any(~np.isfinite(ends)):
        raise ValueError("event boundaries must be finite")
    if np.any(ends < starts):
        raise ValueError("every event must end at or after its start")
    frame = pd.DataFrame({START: starts, END: ends})
    for name, values in columns.items():
        values = np.asarray(values)
        if values.shape[0] != starts.shape[0]:
            raise ValueError(
                f"column {name!r} has {values.shape[0]} values for {starts.size} events"
            )
        frame[name] = values
    frame[DURATION] = frame[END] - frame[START]
    return frame.sort_values(START, kind="stable").reset_index(drop=True)


def empty_events() -> pd.DataFrame:
    return make_events([], [])


def validate_events(events: pd.DataFrame) -> pd.DataFrame:
    """Check required columns, recompute durations and sort by onset."""
    missing = [column for column in REQUIRED_COLUMNS if column not in events.columns]
    if missing:
        raise ValueError(f"event table is missing columns {missing}")
    extra = {c: events[c].to_numpy() for c in events.columns if c not in (START, END, DURATION)}
    return make_events(events[START].to_numpy(), events[END].to_numpy(), **extra)


def events_from_mask(mask: np.ndarray, sf: float) -> pd.DataFrame:
    """Turn every run of True samples into an event spanning [first, last + 1) samples."""
    mask = np.asarray(mask, dtype=bool).ravel()
    if not mask.any():
        return empty_events()
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return make_events(edges[0::2] / sf, edges[1::2] / sf)


def event_sample_bounds(
    events: pd.DataFrame, sf: float, n_samples: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return half-open sample index bounds [i0, i1) clipped to the signal."""
    i0 = np.clip(np.round(events[START].to_numpy() * sf).astype(np.int64), 0, n_samples)
    i1 = np.clip(np.round(events[END].to_numpy() * sf).astype(np.int64), 0, n_samples)
    return i0, np.maximum(i0, i1)


def events_to_mask(events: pd.DataFrame, n_samples: int, sf: float) -> np.ndarray:
    """Boolean sample mask that is True inside any event."""
    if len(events) == 0:
        return np.zeros(n_samples, dtype=bool)
    i0, i1 = event_sample_bounds(events, sf, n_samples)
    delta = np.zeros(n_samples + 1, dtype=np.int64)
    np.add.at(delta, i0, 1)
    np.add.at(delta, i1, -1)
    return np.cumsum(delta)[:-1] > 0


def merge_close_events(events: pd.DataFrame, max_gap: float) -> pd.DataFrame:
    """Merge events whose gap is shorter than max_gap seconds; overlapping events always merge."""
    if len(events) == 0:
        return empty_events()
    ordered = events.sort_values(START, kind="stable")
    starts = ordered[START].to_numpy()
    ends = np.maximum.accumulate(ordered[END].to_numpy())
    new_group = np.concatenate(([True], starts[1:] - ends[:-1] >= max_gap))
    group = np.cumsum(new_group) - 1
    merged_starts = starts[new_group]
    merged_ends = np.full(group[-1] + 1, -np.inf)
    np.maximum.at(merged_ends, group, ordered[END].to_numpy())
    return make_events(merged_starts, merged_ends)


def filter_by_duration(
    events: pd.DataFrame, min_duration: float | None = None, max_duration: float | None = None
) -> pd.DataFrame:
    durations = events[END] - events[START]
    keep = np.ones(len(events), dtype=bool)
    if min_duration is not None:
        keep &= durations.to_numpy() >= min_duration
    if max_duration is not None:
        keep &= durations.to_numpy() <= max_duration
    return events.loc[keep].reset_index(drop=True)


def fraction_inside(events: pd.DataFrame, allowed: np.ndarray, sf: float) -> np.ndarray:
    """Fraction of each event's samples that fall inside the allowed mask."""
    allowed = np.asarray(allowed, dtype=bool)
    if len(events) == 0:
        return np.zeros(0)
    i0, i1 = event_sample_bounds(events, sf, allowed.size)
    cumulative = np.concatenate(([0], np.cumsum(allowed)))
    lengths = i1 - i0
    inside = cumulative[i1] - cumulative[i0]
    return np.divide(inside, lengths, out=np.zeros(len(events)), where=lengths > 0)


def restrict_to_mask(
    events: pd.DataFrame, allowed: np.ndarray, sf: float, min_fraction: float = 0.5
) -> pd.DataFrame:
    """Keep events with at least min_fraction of their samples inside the allowed mask."""
    keep = fraction_inside(events, allowed, sf) >= min_fraction
    return events.loc[keep].reset_index(drop=True)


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


def clip_to_window(events: pd.DataFrame, tmin: float, tmax: float) -> pd.DataFrame:
    """Events overlapping [tmin, tmax), with boundaries clipped to the window."""
    overlapping = (events[END] > tmin) & (events[START] < tmax)
    clipped = events.loc[overlapping].copy()
    clipped[START] = clipped[START].clip(lower=tmin)
    clipped[END] = clipped[END].clip(upper=tmax)
    clipped[DURATION] = clipped[END] - clipped[START]
    return clipped.reset_index(drop=True)


def shift(events: pd.DataFrame, offset: float) -> pd.DataFrame:
    shifted = events.copy()
    shifted[START] = shifted[START] + offset
    shifted[END] = shifted[END] + offset
    if "peak" in shifted.columns:
        shifted["peak"] = shifted["peak"] + offset
    return shifted


def density_per_minute(events: pd.DataFrame, minutes: float) -> float:
    return float(len(events) / minutes) if minutes > 0 else float("nan")
