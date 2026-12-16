"""Leave-one-excerpt-out comparison of candidate classifiers on identical DREAMS candidates.

The protocol is that of `spindlebench.ml.models.cross_validate`: each excerpt is held out in
turn, the probability threshold is chosen from out-of-fold probabilities inside the training
excerpts, and gold events no candidate covers count as misses.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone

from spindlebench.evaluation import gold_standard, pool, score_detector
from spindlebench.evaluation.gold import EvaluationTarget
from spindlebench.ml import best_threshold, kept_events, out_of_fold
from spindlebench.recording import Recording
from spindlebench.vision.windows import WINDOW, candidate_windows, traces


def recording_windows(
    recordings: Sequence[Recording], candidates: pd.DataFrame, length: float = WINDOW
) -> np.ndarray:
    """Windows of every candidate row, in row order, from that row's recording."""
    by_id = {r.id: r for r in recordings}
    sf = {r.sf for r in recordings}
    if len(sf) != 1:
        raise ValueError("recordings must share one sampling rate")
    out = np.zeros((len(candidates), 3, round(length * sf.pop())), dtype=np.float32)
    for rid, rows in candidates.groupby("recording", sort=False).groups.items():
        recording = by_id[rid]
        position = candidates.index.get_indexer(rows)
        out[position] = candidate_windows(
            candidates.loc[rows], traces(recording.signal, recording.sf), recording.sf, length
        )
    return out


def flat(windows: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(windows.reshape(len(windows), -1))


def cross_validate_estimator(
    frame: pd.DataFrame,
    x: pd.DataFrame,
    estimator,
    missed: Mapping[str, int] | None = None,
    inner_splits: int = 3,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Held-out probabilities, thresholds and keep decisions, and the model fitted per fold."""
    y = frame["label"].to_numpy(dtype=int)
    groups = frame["recording"].to_numpy()
    missed = dict(missed or {})
    x = x.reset_index(drop=True)
    probability = np.full(len(frame), np.nan)
    threshold = np.full(len(frame), np.nan)
    models = {}
    for held_out in pd.unique(groups):
        test = groups == held_out
        train = ~test
        inner = out_of_fold(estimator, x[train], y[train], groups[train], inner_splits)
        n_missed = sum(missed.get(g, 0) for g in pd.unique(groups[train]))
        threshold[test] = best_threshold(inner, y[train], n_missed)
        fitted = clone(estimator).fit(x[train], y[train])
        probability[test] = fitted.predict_proba(x[test])[:, 1]
        models[held_out] = fitted
    out = frame[["recording", "start", "end", "label"]].reset_index(drop=True)
    out["probability"] = probability
    out["threshold"] = threshold
    out["keep"] = probability >= threshold
    return out, models


def expert_targets(
    recordings: Sequence[Recording], union: Mapping[str, EvaluationTarget]
) -> dict[str, EvaluationTarget]:
    """Expert 1 alone, inside the union window, on the excerpts expert 2 also scored."""
    targets = {}
    for recording in recordings:
        if "expert2" not in recording.annotations or recording.id not in union:
            continue
        target = gold_standard(recording, "expert1", window=union[recording.id].window)
        if target is not None:
            targets[recording.id] = target
    return targets


def score_predictions(
    predictions: pd.DataFrame, targets: Mapping[str, EvaluationTarget], keep: str = "keep"
) -> pd.DataFrame:
    """Warby by-event scores per recording of the kept candidates, re-matched to the gold."""
    tables = kept_events(predictions, list(targets), keep)
    return score_detector(targets, tables, by_sample=False)


def human_scores(
    recordings: Sequence[Recording], targets: Mapping[str, EvaluationTarget]
) -> pd.DataFrame:
    """Expert 2 scored against `targets` (expert 1), the like-for-like human reference."""
    second = {r.id: r.annotations["expert2"] for r in recordings if "expert2" in r.annotations}
    return score_detector(targets, second, by_sample=False)


def leaderboard(scores: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Pooled counts and scores, one row per model."""
    rows = [pool(frame).assign(model=name) for name, frame in scores.items()]
    columns = ["model", "n_gold", "n_detected", "tp", "fp", "fn", "precision", "recall", "f1"]
    return pd.concat(rows, ignore_index=True)[columns]
