"""Threshold sweeps and honest (leave-one-recording-out) threshold tuning."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from spindlebench.detectors.base import Detector
from spindlebench.evaluation.gold import EvaluationTarget
from spindlebench.evaluation.matching import match_events
from spindlebench.evaluation.metrics import DEFAULT_IOU, counts_to_scores
from spindlebench.recording import Recording
from spindlebench.staging import NREM

DEFAULT_FACTORS = tuple(np.round(np.arange(0.5, 2.01, 0.1), 2))


def sweep_counts(
    detector: Detector,
    recordings: Iterable[Recording],
    targets: Mapping[str, EvaluationTarget],
    factors: Iterable[float] = DEFAULT_FACTORS,
    stages: str | Iterable[str] | None = NREM,
    threshold: float = DEFAULT_IOU,
) -> pd.DataFrame:
    """TP/FP/FN of the detector with every threshold scaled by each factor, per recording."""
    rows = []
    for recording in recordings:
        target = targets.get(recording.id)
        if target is None:
            continue
        for factor in factors:
            events = target.restrict(detector.scaled(factor).detect_recording(recording, stages))
            matching = match_events(target.events, events, threshold)
            rows.append(
                {
                    "recording": recording.id,
                    "factor": float(factor),
                    "tp": matching.tp,
                    "fp": matching.fp,
                    "fn": matching.fn,
                    "n_gold": matching.n_gold,
                    "n_detected": matching.n_detected,
                }
            )
    return pd.DataFrame(rows)


def pooled_curve(counts: pd.DataFrame, parameter: str = "factor") -> pd.DataFrame:
    """Precision, recall and F1 per parameter value with counts summed over recordings."""
    summed = counts.groupby(parameter)[["tp", "fp", "fn", "n_gold", "n_detected"]].sum()
    scores = summed.apply(
        lambda row: pd.Series(counts_to_scores(row["tp"], row["fp"], row["fn"])), axis=1
    )
    return pd.concat([summed, scores], axis=1).reset_index()


def best_parameter(curve: pd.DataFrame, parameter: str = "factor", default: float = 1.0) -> float:
    """Value with the highest F1; ties go to the value closest to the default."""
    ranked = curve.assign(distance=(curve[parameter] - default).abs())
    ranked = ranked.sort_values(["f1", "distance"], ascending=[False, True])
    return float(ranked[parameter].iloc[0])


def leave_one_out(
    counts: pd.DataFrame,
    parameter: str = "factor",
    group: str = "recording",
    default: float = 1.0,
) -> pd.DataFrame:
    """Tune on all recordings but one, score the held-out one; compare with default and oracle."""
    rows = []
    for held_out in counts[group].unique():
        train = counts.loc[counts[group] != held_out]
        test = counts.loc[counts[group] == held_out]
        chosen = best_parameter(pooled_curve(train, parameter), parameter, default)
        test_curve = pooled_curve(test, parameter).set_index(parameter)
        oracle = best_parameter(test_curve.reset_index(), parameter, default)
        rows.append(
            {
                group: held_out,
                "chosen": chosen,
                "oracle": oracle,
                "tp": test_curve.loc[chosen, "tp"],
                "fp": test_curve.loc[chosen, "fp"],
                "fn": test_curve.loc[chosen, "fn"],
                "f1_tuned": test_curve.loc[chosen, "f1"],
                "f1_default": test_curve.loc[default, "f1"]
                if default in test_curve.index
                else np.nan,
                "f1_oracle": test_curve.loc[oracle, "f1"],
            }
        )
    return pd.DataFrame(rows)
