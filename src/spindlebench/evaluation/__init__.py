"""Agreement between detections and gold standards, following Warby et al. (2014)."""

from spindlebench.evaluation.benchmark import (
    pairwise_agreement,
    pooled_pairwise_agreement,
    score_detector,
    score_many,
    score_recording,
)
from spindlebench.evaluation.gold import (
    DEFAULT_GOLD,
    GOLD_KINDS,
    EvaluationTarget,
    gold_standard,
    gold_standards,
)
from spindlebench.evaluation.matching import Matching, match_events, overlap_pairs
from spindlebench.evaluation.metrics import (
    DEFAULT_IOU,
    counts_to_scores,
    event_scores,
    iou_sweep,
    pool,
    sample_scores,
)
from spindlebench.evaluation.tuning import (
    DEFAULT_FACTORS,
    best_parameter,
    leave_one_out,
    pooled_curve,
    sweep_counts,
)

__all__ = [
    "DEFAULT_FACTORS",
    "DEFAULT_GOLD",
    "DEFAULT_IOU",
    "GOLD_KINDS",
    "EvaluationTarget",
    "Matching",
    "best_parameter",
    "counts_to_scores",
    "event_scores",
    "gold_standard",
    "gold_standards",
    "iou_sweep",
    "leave_one_out",
    "match_events",
    "overlap_pairs",
    "pairwise_agreement",
    "pool",
    "pooled_curve",
    "pooled_pairwise_agreement",
    "sample_scores",
    "score_detector",
    "score_many",
    "score_recording",
    "sweep_counts",
]
