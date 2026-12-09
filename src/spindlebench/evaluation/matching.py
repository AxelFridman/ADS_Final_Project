"""By-event matching with Warby et al.'s (2014) intersection-over-union rule.

Follows Supplementary Figure 11 of the paper: pairs whose overlap ``O_ED = |E ∩ D| / |E ∪ D|``
exceeds the threshold are candidates; a first round keeps pairs that are each other's best match
(ties to the lowest index), a second round repeats this among the leftover one-sided best matches.
Matched pairs are true positives, unmatched gold events false negatives and unmatched
detections false positives.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PAIR_COLUMNS = ("gold", "detected", "intersection", "union", "iou")


def overlap_pairs(gold: pd.DataFrame, detected: pd.DataFrame) -> pd.DataFrame:
    """Every intersecting (gold, detected) pair with its intersection, union and IoU."""
    empty = pd.DataFrame({name: pd.Series(dtype=float) for name in PAIR_COLUMNS})
    if len(gold) == 0 or len(detected) == 0:
        return empty.astype({"gold": int, "detected": int})
    g_start = gold["start"].to_numpy(float)
    g_end = gold["end"].to_numpy(float)
    d_start = detected["start"].to_numpy(float)
    d_end = detected["end"].to_numpy(float)
    order = np.argsort(d_start, kind="stable")
    sorted_start = d_start[order]
    reach = np.maximum.accumulate(d_end[order])
    upper = np.searchsorted(sorted_start, g_end, side="left")
    lower = np.searchsorted(reach, g_start, side="right")
    counts = np.clip(upper - lower, 0, None)
    if counts.sum() == 0:
        return empty.astype({"gold": int, "detected": int})
    gi = np.repeat(np.arange(len(gold)), counts)
    offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    dj = order[np.repeat(lower, counts) + offsets]
    inter = np.minimum(g_end[gi], d_end[dj]) - np.maximum(g_start[gi], d_start[dj])
    keep = inter > 0
    gi, dj, inter = gi[keep], dj[keep], inter[keep]
    union = (g_end[gi] - g_start[gi]) + (d_end[dj] - d_start[dj]) - inter
    pairs = pd.DataFrame(
        {"gold": gi, "detected": dj, "intersection": inter, "union": union, "iou": inter / union}
    )
    return pairs.sort_values(["gold", "detected"]).reset_index(drop=True)


def _mutual_best(candidates: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pairs that are the best match from both sides, and all one-sided best matches."""
    by_gold = candidates.sort_values(["gold", "iou", "detected"], ascending=[True, False, True])
    best_for_gold = by_gold.drop_duplicates("gold")
    by_detection = candidates.sort_values(
        ["detected", "iou", "gold"], ascending=[True, False, True]
    )
    best_for_detection = by_detection.drop_duplicates("detected")
    keys = ["gold", "detected"]
    one_sided = pd.concat([best_for_gold, best_for_detection]).drop_duplicates(keys)
    both = best_for_gold.merge(best_for_detection[keys], on=keys)
    return both, one_sided


@dataclass(frozen=True)
class Matching:
    """Result of matching detections against gold events."""

    pairs: pd.DataFrame
    n_gold: int
    n_detected: int
    threshold: float

    @property
    def tp(self) -> int:
        return len(self.pairs)

    @property
    def fp(self) -> int:
        return self.n_detected - self.tp

    @property
    def fn(self) -> int:
        return self.n_gold - self.tp

    @property
    def precision(self) -> float:
        return ratio(self.tp, self.n_detected)

    @property
    def recall(self) -> float:
        return ratio(self.tp, self.n_gold)

    @property
    def f1(self) -> float:
        return ratio(2 * self.tp, self.n_gold + self.n_detected)

    def gold_matched(self) -> np.ndarray:
        flags = np.zeros(self.n_gold, dtype=bool)
        flags[self.pairs["gold"].to_numpy(int)] = True
        return flags

    def detected_matched(self) -> np.ndarray:
        flags = np.zeros(self.n_detected, dtype=bool)
        flags[self.pairs["detected"].to_numpy(int)] = True
        return flags


def ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else float("nan")


def match_events(gold: pd.DataFrame, detected: pd.DataFrame, threshold: float = 0.2) -> Matching:
    """Warby's two-round mutual-best matching on IoU strictly above `threshold`."""
    pairs = overlap_pairs(gold, detected)
    candidates = pairs.loc[pairs["iou"] > threshold]
    matched = []
    if len(candidates):
        first, one_sided = _mutual_best(candidates)
        matched.append(first)
        leftover = one_sided.loc[
            ~one_sided["gold"].isin(first["gold"]) & ~one_sided["detected"].isin(first["detected"])
        ]
        if len(leftover):
            second, _ = _mutual_best(leftover)
            matched.append(second)
    result = (
        pd.concat(matched).sort_values("gold").reset_index(drop=True)
        if matched
        else pairs.iloc[0:0]
    )
    return Matching(result, len(gold), len(detected), threshold)
