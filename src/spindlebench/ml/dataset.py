"""Candidate tables with signal features and Warby-matched labels, one row per candidate."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from spindlebench.detectors.a7 import FEATURES as A7_FEATURES
from spindlebench.detectors.a7 import A7Detector
from spindlebench.detectors.base import Detector
from spindlebench.dsp import bandpass
from spindlebench.evaluation.gold import EvaluationTarget
from spindlebench.evaluation.matching import match_events
from spindlebench.evaluation.metrics import DEFAULT_IOU
from spindlebench.events import event_sample_bounds, restrict_to_mask
from spindlebench.features import (
    CONTEXT_BANDS,
    SIGMA_BAND,
    background_ratio,
    characterize,
    context_powers,
    envelope_peak,
)
from spindlebench.ml.candidates import candidates_for, vote_column
from spindlebench.recording import Recording
from spindlebench.staging import N2, NREM

SIGNAL_FEATURES = (
    "duration",
    "frequency",
    "amplitude",
    "raw_amplitude",
    "sigma_rms",
    "envelope_peak",
    "oscillations",
    "symmetry",
    "background_ratio",
    *(f"rel_{band}" for band in CONTEXT_BANDS),
    "log_power",
    *(f"a7_{name}" for name in A7_FEATURES),
)
ABSOLUTE_FEATURES = (
    "amplitude",
    "raw_amplitude",
    "sigma_rms",
    "envelope_peak",
    "log_power",
    "a7_abs_sigma_power",
)


def feature_columns(detector_names: Iterable[str] = (), scale_free: bool = False) -> list[str]:
    """Model inputs: signal features (without microvolt-scale ones if `scale_free`), then votes."""
    columns = [c for c in SIGNAL_FEATURES if not (scale_free and c in ABSOLUTE_FEATURES)]
    votes = [vote_column(name) for name in detector_names]
    return columns + votes + (["n_votes"] if votes else [])


def candidate_features(
    candidates: pd.DataFrame, signal: np.ndarray, sf: float, a7_baseline: np.ndarray
) -> pd.DataFrame:
    """Candidates with every signal feature appended; A7 features are maxima inside each event."""
    signal = np.asarray(signal, dtype=float)
    frame = candidates.reset_index(drop=True)
    if len(frame) == 0:
        return frame.assign(
            **{c: pd.Series(dtype=float) for c in SIGNAL_FEATURES if c != "duration"}
        )
    sigma = bandpass(signal, sf, *SIGMA_BAND)
    frame = frame.join(characterize(frame, signal, sf, sigma))
    frame = frame.join(context_powers(frame, signal, sf))
    frame["background_ratio"] = background_ratio(frame, sigma, sf)
    frame["envelope_peak"] = envelope_peak(frame, sigma, sf)
    baseline = np.asarray(a7_baseline, dtype=bool)
    a7 = A7Detector().features(signal, sf, baseline) if baseline.any() else None
    i0, i1 = event_sample_bounds(frame, sf, signal.size)
    for name in A7_FEATURES:
        values = getattr(a7, name) if a7 is not None else np.full(signal.size, np.nan)
        frame[f"a7_{name}"] = [
            np.nanmax(values[a:b]) if b > a and np.isfinite(values[a:b]).any() else np.nan
            for a, b in zip(i0, i1, strict=True)
        ]
    return frame


def run_detectors(
    detectors: Mapping[str, Detector], recording: Recording, stages=NREM
) -> dict[str, pd.DataFrame]:
    return {name: det.detect_recording(recording, stages) for name, det in detectors.items()}


def truth_target(recording: Recording, key: str = "truth", stages=NREM) -> EvaluationTarget:
    """Evaluation target from an annotation table, e.g. the true spindles of a simulation."""
    mask = recording.stage_mask(stages)
    events = recording.annotations[key]
    kept = restrict_to_mask(events, mask, recording.sf)
    return EvaluationTarget(
        recording_id=recording.id,
        kind=key,
        events=kept,
        mask=mask,
        window=(0.0, recording.duration),
        sf=recording.sf,
        raters=(key,),
        excluded=len(events) - len(kept),
    )


def label_candidates(
    candidates: pd.DataFrame, gold: pd.DataFrame, threshold: float = DEFAULT_IOU
) -> np.ndarray:
    """1 for candidates matched to a gold event by Warby's rule, else 0."""
    return match_events(gold, candidates, threshold).detected_matched().astype(int)


def recording_candidates(
    recording: Recording,
    detections: Mapping[str, pd.DataFrame],
    target: EvaluationTarget | None = None,
    base: str | None = None,
    threshold: float = DEFAULT_IOU,
) -> tuple[pd.DataFrame, int]:
    """Feature table of one recording and the number of target events no candidate matches.

    Candidates are the union of all detections (or the `base` detector's events) restricted
    to the target's evaluation region; without a target they are unlabelled.
    """
    candidates = candidates_for(detections, base)
    if target is not None:
        candidates = target.restrict(candidates)
    frame = candidate_features(candidates, recording.signal, recording.sf, recording.stage_mask(N2))
    frame.insert(0, "recording", recording.id)
    if target is None:
        return frame, 0
    frame["label"] = label_candidates(frame, target.events, threshold)
    return frame, len(target.events) - int(frame["label"].sum())


def build_dataset(
    recordings: Sequence[Recording],
    detections: Mapping[str, Mapping[str, pd.DataFrame]],
    targets: Mapping[str, EvaluationTarget] | None = None,
    base: str | None = None,
    threshold: float = DEFAULT_IOU,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Stack candidate tables; `detections` maps recording id to {detector: events}.

    With `targets`, recordings without one are skipped and the second value gives, per
    recording, the target events that no candidate matches (misses no filter can recover).
    """
    frames, missed = [], {}
    for recording in recordings:
        target = targets.get(recording.id) if targets is not None else None
        if targets is not None and target is None:
            continue
        frame, missed[recording.id] = recording_candidates(
            recording, detections[recording.id], target, base, threshold
        )
        frames.append(frame)
    filled = [frame for frame in frames if len(frame)] or frames[:1]
    data = pd.concat(filled, ignore_index=True) if filled else pd.DataFrame()
    return data, missed
