"""DREAMS: every variant scored against the experts, the cross-validated filter, the final model."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from spindlebench.datasets import dreams
from spindlebench.detectors import DETECTORS, PRIMARY, Detector
from spindlebench.evaluation import (
    DEFAULT_FACTORS,
    EvaluationTarget,
    gold_standards,
    leave_one_out,
    pool,
    pooled_curve,
    score_detector,
    score_many,
    sweep_counts,
)
from spindlebench.events import validate_events
from spindlebench.ml import (
    FilteredDetector,
    build_dataset,
    cross_validate,
    feature_columns,
    feature_importance,
    kept_events,
)
from spindlebench.pipeline.store import read_table, results_path, slug, write_object, write_table
from spindlebench.pipeline.variants import (
    FACTORS,
    FILTERED,
    derive,
    detection_plan,
    run_plan,
    split_variant,
)
from spindlebench.recording import Recording

FILTER_MODEL = "logistic"
GOLD = "union"


def filter_features() -> list[str]:
    """Scale-free features and detector votes: the filter must transfer across montages."""
    return feature_columns(PRIMARY, scale_free=True)


def dreams_dir() -> Path:
    return results_path("dreams")


def model_path() -> Path:
    return results_path("models", "filter.pkl")


def cached_detections(
    recording: Recording, plan: dict[str, Detector], folder: Path, refresh: bool = False
) -> dict[str, pd.DataFrame]:
    """Base variants of one recording, read from `folder` when every table is already there."""
    files = {name: folder / "events" / slug(name) / f"{recording.id}.csv.gz" for name in plan}
    if not refresh and all(path.exists() for path in files.values()):
        return {name: validate_events(read_table(path)) for name, path in files.items()}
    detections = run_plan(recording, plan)
    for name, path in files.items():
        write_table(detections[name], path)
    return detections


def with_variant_columns(frame: pd.DataFrame, column: str = "detector") -> pd.DataFrame:
    """Rename the variant column and add the detector name and threshold factor."""
    out = frame.rename(columns={column: "variant"})
    parts = out["variant"].map(split_variant)
    out.insert(1, "detector", parts.map(lambda part: part[0]))
    out.insert(2, "factor", parts.map(lambda part: part[1]))
    return out


def run_expert_benchmark(
    factors: Sequence[float] = FACTORS, refresh: bool = False, model: str = FILTER_MODEL
) -> dict[str, pd.DataFrame]:
    """Score every variant on DREAMS and train the filter later applied to Sleep-EDF.

    The `filtered` variant scored here is leave-one-excerpt-out; the saved model is then
    refitted on every excerpt.
    """
    folder = dreams_dir()
    recordings = dreams.load_all()
    targets = gold_standards(recordings, GOLD)
    plan = detection_plan(factors=factors)
    detections = {}
    for recording in recordings:
        tables = cached_detections(recording, plan, folder, refresh)
        tables.update(derive(tables, recording))
        detections[recording.id] = tables
    primary = {rid: {name: tables[name] for name in PRIMARY} for rid, tables in detections.items()}
    candidates, missed = build_dataset(recordings, primary, targets)
    features = filter_features()
    predictions = cross_validate(candidates, features, model, missed)
    for rid, events in kept_events(predictions, list(detections)).items():
        detections[rid][FILTERED] = events
    variants = list(next(iter(detections.values())))
    tables = {variant: {rid: t[variant] for rid, t in detections.items()} for variant in variants}
    scores = with_variant_columns(score_many(targets, tables))
    expert1 = gold_standards(recordings, "expert1")
    second = {r.id: r.annotations["expert2"] for r in recordings if "expert2" in r.annotations}
    outputs = {
        "scores": scores,
        "pooled": pool(scores, ["variant", "detector", "factor"]),
        "human": score_detector(expert1, second),
        "candidates": candidates,
        "predictions": predictions,
        "missed": pd.DataFrame({"recording": list(missed), "missed": list(missed.values())}),
        "importance": feature_importance(candidates, features, model),
    }
    for name, frame in outputs.items():
        write_table(frame, folder / f"{name}.csv")
    write_object(FilteredDetector.train(candidates, features, model, missed), model_path())
    return outputs


def sweep_path(name: str, recording_id: str) -> Path:
    return dreams_dir() / "sweeps" / slug(name) / f"{recording_id}.csv.gz"


def sweep_recording(
    name: str, recording: Recording, target: EvaluationTarget, factors: Sequence[float]
) -> Path:
    """Counts of one detector on one excerpt at every threshold factor, written to its cache."""
    counts = sweep_counts(DETECTORS[name], [recording], {recording.id: target}, factors)
    return write_table(counts, sweep_path(name, recording.id))


def run_threshold_sweeps(
    names: Sequence[str] = PRIMARY,
    factors: Sequence[float] = DEFAULT_FACTORS,
    workers: int = 4,
    refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Every threshold of each detector scaled by each factor, and honest threshold tuning.

    `sweep_counts` holds TP/FP/FN per detector, excerpt and factor (cached per detector and
    excerpt), `sweep_curves` the pooled precision, recall and F1, and `tuning` the factor
    chosen on seven excerpts and scored on the eighth, next to the default and the oracle.
    """
    recordings = dreams.load_all()
    targets = gold_standards(recordings, GOLD)
    jobs = [(name, r) for name in names for r in recordings if r.id in targets]
    pending = [(name, r) for name, r in jobs if refresh or not sweep_path(name, r.id).exists()]
    Parallel(n_jobs=workers)(
        delayed(sweep_recording)(name, r, targets[r.id], tuple(factors)) for name, r in pending
    )
    counts = pd.concat(
        [read_table(sweep_path(name, r.id)).assign(detector=name) for name, r in jobs],
        ignore_index=True,
    )
    groups = counts.groupby("detector", sort=False)
    outputs = {
        "sweep_counts": counts,
        "sweep_curves": pd.concat(
            [pooled_curve(group).assign(detector=name) for name, group in groups],
            ignore_index=True,
        ),
        "tuning": pd.concat(
            [leave_one_out(group).assign(detector=name) for name, group in groups],
            ignore_index=True,
        ),
    }
    for name, frame in outputs.items():
        write_table(frame, dreams_dir() / f"{name}.csv")
    return outputs


def load_expert_results(names: Sequence[str] | None = None) -> dict[str, pd.DataFrame]:
    folder = dreams_dir()
    names = names or (
        "scores",
        "pooled",
        "human",
        "candidates",
        "predictions",
        "missed",
        "importance",
    )
    return {name: read_table(folder / f"{name}.csv") for name in names}
