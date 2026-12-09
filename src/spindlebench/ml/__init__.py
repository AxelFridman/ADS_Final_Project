"""Learning which detector candidates are spindles: candidates, features, models and a filter."""

from spindlebench.ml.candidates import (
    build_candidates,
    candidates_for,
    detector_candidates,
    overlap_votes,
    overlaps_any,
    vote_column,
)
from spindlebench.ml.dataset import (
    ABSOLUTE_FEATURES,
    SIGNAL_FEATURES,
    build_dataset,
    candidate_features,
    feature_columns,
    label_candidates,
    recording_candidates,
    run_detectors,
    truth_target,
)
from spindlebench.ml.filter import FilteredDetector
from spindlebench.ml.models import (
    MODELS,
    THRESHOLDS,
    best_threshold,
    cross_validate,
    f1_curve,
    feature_importance,
    kept_events,
    logistic_coefficients,
    make_model,
    out_of_fold,
)

__all__ = [
    "ABSOLUTE_FEATURES",
    "MODELS",
    "SIGNAL_FEATURES",
    "THRESHOLDS",
    "FilteredDetector",
    "best_threshold",
    "build_candidates",
    "build_dataset",
    "candidate_features",
    "candidates_for",
    "cross_validate",
    "detector_candidates",
    "f1_curve",
    "feature_columns",
    "feature_importance",
    "kept_events",
    "label_candidates",
    "logistic_coefficients",
    "make_model",
    "out_of_fold",
    "overlap_votes",
    "overlaps_any",
    "recording_candidates",
    "run_detectors",
    "truth_target",
    "vote_column",
]
