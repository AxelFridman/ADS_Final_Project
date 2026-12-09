"""DREAMS: every variant scored against the experts, the cross-validated filter, the final model."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from spindlebench.datasets import dreams
from spindlebench.detectors import PRIMARY, Detector
from spindlebench.evaluation import gold_standards, pool, score_detector, score_many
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
