"""By-event and by-sample agreement scores (Warby et al., 2014)."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from spindlebench.evaluation.matching import Matching, match_events, ratio
from spindlebench.events import events_to_mask

DEFAULT_IOU = 0.2


def counts_to_scores(tp: float, fp: float, fn: float) -> dict[str, float]:
    return {
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def event_scores(
    gold: pd.DataFrame, detected: pd.DataFrame, threshold: float = DEFAULT_IOU
) -> dict[str, float]:
    """Counts, precision/recall/F1 and timing errors of matched pairs."""
    matching = match_events(gold, detected, threshold)
    return {**matching_summary(matching), **timing_errors(matching, gold, detected)}


def matching_summary(matching: Matching) -> dict[str, float]:
    return {
        "n_gold": matching.n_gold,
        "n_detected": matching.n_detected,
        "tp": matching.tp,
        "fp": matching.fp,
        "fn": matching.fn,
        **counts_to_scores(matching.tp, matching.fp, matching.fn),
        "mean_iou": float(matching.pairs["iou"].mean()) if matching.tp else float("nan"),
    }


def timing_errors(
    matching: Matching, gold: pd.DataFrame, detected: pd.DataFrame
) -> dict[str, float]:
    """Median onset, offset and duration differences (detected minus gold) of matched pairs."""
    if matching.tp == 0:
        return {"onset_error": np.nan, "offset_error": np.nan, "duration_error": np.nan}
    g = gold.iloc[matching.pairs["gold"].to_numpy(int)]
    d = detected.iloc[matching.pairs["detected"].to_numpy(int)]
    return {
        "onset_error": float(np.median(d["start"].to_numpy() - g["start"].to_numpy())),
        "offset_error": float(np.median(d["end"].to_numpy() - g["end"].to_numpy())),
        "duration_error": float(np.median(d["duration"].to_numpy() - g["duration"].to_numpy())),
    }


def sample_scores(
    gold: pd.DataFrame,
    detected: pd.DataFrame,
    n_samples: int,
    sf: float,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """By-sample confusion counts inside `mask`, with F1, Cohen's kappa and MCC."""
    truth = events_to_mask(gold, n_samples, sf)
    guess = events_to_mask(detected, n_samples, sf)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        truth, guess = truth[mask], guess[mask]
    tp = float(np.sum(truth & guess))
    fp = float(np.sum(~truth & guess))
    fn = float(np.sum(truth & ~guess))
    tn = float(np.sum(~truth & ~guess))
    total = tp + fp + fn + tn
    observed = ratio(tp + tn, total)
    expected = ratio((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn), total * total)
    kappa = ratio(observed - expected, 1.0 - expected) if total else float("nan")
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ratio(tp * tn - fp * fn, denominator)
    return {
        "sample_tp": tp,
        "sample_fp": fp,
        "sample_fn": fn,
        "sample_tn": tn,
        "sample_precision": ratio(tp, tp + fp),
        "sample_recall": ratio(tp, tp + fn),
        "sample_f1": ratio(2 * tp, 2 * tp + fp + fn),
        "sample_kappa": kappa,
        "sample_mcc": mcc,
    }


def iou_sweep(
    gold: pd.DataFrame, detected: pd.DataFrame, thresholds: Iterable[float]
) -> pd.DataFrame:
    """Event counts and F1 for a range of overlap thresholds."""
    rows = []
    for threshold in thresholds:
        summary = matching_summary(match_events(gold, detected, threshold))
        rows.append({"iou_threshold": float(threshold), **summary})
    return pd.DataFrame(rows)


def pool(frame: pd.DataFrame, by: str | list[str] | None = None) -> pd.DataFrame:
    """Sum TP/FP/FN (and event totals) over rows, then recompute the scores."""
    columns = ["tp", "fp", "fn", "n_gold", "n_detected"]
    grouped = frame.groupby(by, sort=False) if by else None
    summed = grouped[columns].sum() if grouped is not None else frame[columns].sum().to_frame().T
    scores = summed.apply(
        lambda row: pd.Series(counts_to_scores(row["tp"], row["fp"], row["fn"])), axis=1
    )
    result = pd.concat([summed, scores], axis=1)
    result["count_ratio"] = result["n_detected"] / result["n_gold"]
    return result.reset_index() if grouped is not None else result.reset_index(drop=True)
