"""Classifiers that accept or reject candidate spindles, validated across recordings.

Every evaluation holds out whole recordings, and the probability threshold is chosen inside
the training recordings only (out-of-fold, maximising F1 with unproposed gold events counted
as misses), so no number reported for a recording was tuned on it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from spindlebench.evaluation.metrics import counts_to_scores
from spindlebench.events import make_events

MODELS = ("logistic", "forest", "boosting")
THRESHOLDS = np.round(np.arange(0.02, 0.981, 0.01), 2)


def make_model(name: str, seed: int = 0):
    """Unfitted classifier with balanced class weights; missing features are imputed."""
    if name == "logistic":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=5000),
        )
    if name == "forest":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                n_jobs=1,
                random_state=seed,
            ),
        )
    if name == "boosting":
        return HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=seed,
        )
    raise ValueError(f"unknown model {name!r}; choose from {MODELS}")


def f1_curve(
    probability: np.ndarray,
    label: np.ndarray,
    missed: int = 0,
    thresholds: Sequence[float] = THRESHOLDS,
) -> pd.DataFrame:
    """Counts and scores of keeping candidates with probability >= each threshold."""
    probability = np.asarray(probability, dtype=float)
    label = np.asarray(label, dtype=bool)
    thresholds = np.asarray(thresholds, dtype=float)
    keep = probability[None, :] >= thresholds[:, None]
    tp = (keep & label).sum(axis=1)
    fp = (keep & ~label).sum(axis=1)
    fn = int(label.sum()) - tp + missed
    rows = [counts_to_scores(*counts) for counts in zip(tp, fp, fn, strict=True)]
    frame = pd.DataFrame(rows).fillna(0.0)
    frame.insert(0, "threshold", thresholds)
    frame.insert(1, "tp", tp)
    frame.insert(2, "fp", fp)
    frame.insert(3, "fn", fn)
    return frame


def best_threshold(
    probability: np.ndarray,
    label: np.ndarray,
    missed: int = 0,
    thresholds: Sequence[float] = THRESHOLDS,
) -> float:
    """Threshold of maximal F1; ties resolve to the median of the tied thresholds."""
    curve = f1_curve(probability, label, missed, thresholds)
    best = curve["f1"].max()
    tied = curve.loc[curve["f1"] >= best - 1e-12, "threshold"].to_numpy()
    return float(np.median(tied))


def out_of_fold(
    model, features: pd.DataFrame, label: np.ndarray, groups: np.ndarray, n_splits: int = 3
) -> np.ndarray:
    """Probabilities for every row from a model that never saw that row's group."""
    label = np.asarray(label, dtype=int)
    groups = np.asarray(groups)
    probability = np.full(label.size, np.nan)
    n_splits = min(n_splits, len(np.unique(groups)))
    if n_splits < 2:
        raise ValueError("out-of-fold predictions need at least two groups")
    for train, test in GroupKFold(n_splits=n_splits).split(features, label, groups):
        probability[test] = _fit_predict(
            model, features.iloc[train], label[train], features.iloc[test]
        )
    return probability


def _fit_predict(model, x_train, y_train, x_test) -> np.ndarray:
    if np.unique(y_train).size < 2:
        return np.full(len(x_test), float(y_train[0]) if len(y_train) else 0.0)
    return clone(model).fit(x_train, y_train).predict_proba(x_test)[:, 1]


def cross_validate(
    frame: pd.DataFrame,
    features: Sequence[str],
    model: str = "forest",
    missed: Mapping[str, int] | None = None,
    inner_splits: int = 3,
    seed: int = 0,
) -> pd.DataFrame:
    """Leave-one-recording-out probabilities, thresholds and keep decisions for every candidate."""
    x = frame[list(features)]
    y = frame["label"].to_numpy(dtype=int)
    groups = frame["recording"].to_numpy()
    missed = dict(missed or {})
    estimator = make_model(model, seed)
    probability = np.full(len(frame), np.nan)
    threshold = np.full(len(frame), np.nan)
    for held_out in pd.unique(groups):
        test = groups == held_out
        train = ~test
        inner = out_of_fold(estimator, x[train], y[train], groups[train], inner_splits)
        n_missed = sum(missed.get(g, 0) for g in pd.unique(groups[train]))
        threshold[test] = best_threshold(inner, y[train], n_missed)
        probability[test] = _fit_predict(estimator, x[train], y[train], x[test])
    out = frame[["recording", "start", "end", "label"]].copy()
    out.insert(1, "model", model)
    out["probability"] = probability
    out["threshold"] = threshold
    out["keep"] = probability >= threshold
    return out


def kept_events(
    predictions: pd.DataFrame, recordings: Iterable[str] | None = None, keep: str = "keep"
) -> dict[str, pd.DataFrame]:
    """Accepted candidates as one event table per recording (empty for recordings without any)."""
    names = (
        list(recordings) if recordings is not None else list(pd.unique(predictions["recording"]))
    )
    tables = {}
    for name in names:
        rows = predictions.loc[(predictions["recording"] == name) & predictions[keep].astype(bool)]
        extra = {"probability": rows["probability"].to_numpy()} if "probability" in rows else {}
        tables[name] = make_events(rows["start"].to_numpy(), rows["end"].to_numpy(), **extra)
    return tables


def feature_importance(
    frame: pd.DataFrame,
    features: Sequence[str],
    model: str = "forest",
    n_splits: int = 4,
    n_repeats: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    """Drop in held-out average precision when each feature is shuffled, over group folds."""
    x = frame[list(features)]
    y = frame["label"].to_numpy(dtype=int)
    groups = frame["recording"].to_numpy()
    estimator = make_model(model, seed)
    rows = []
    n_splits = min(n_splits, len(np.unique(groups)))
    for fold, (train, test) in enumerate(GroupKFold(n_splits=n_splits).split(x, y, groups)):
        if np.unique(y[test]).size < 2 or np.unique(y[train]).size < 2:
            continue
        fitted = clone(estimator).fit(x.iloc[train], y[train])
        result = permutation_importance(
            fitted,
            x.iloc[test],
            y[test],
            scoring="average_precision",
            n_repeats=n_repeats,
            random_state=seed,
        )
        rows.append(
            pd.DataFrame(
                {"fold": fold, "feature": list(features), "importance": result.importances_mean}
            )
        )
    table = pd.concat(rows, ignore_index=True)
    summary = table.groupby("feature")["importance"].agg(["mean", "std"]).reset_index()
    return summary.sort_values("mean", ascending=False, ignore_index=True)


def logistic_coefficients(frame: pd.DataFrame, features: Sequence[str]) -> pd.Series:
    """Coefficients of the logistic model on standardised features, fitted on every row."""
    fitted = make_model("logistic").fit(frame[list(features)], frame["label"].to_numpy(dtype=int))
    coefficients = fitted[-1].coef_.ravel()
    return pd.Series(coefficients, index=list(features)).sort_values(key=np.abs, ascending=False)
