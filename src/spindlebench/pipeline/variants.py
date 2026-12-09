"""Every detection variant of the study, and the detectors derived from cached detections.

Base variants run on the signal: the four primary detectors, their literature variants
and the primary detectors with every threshold scaled. Derived variants are computed from
those tables without touching the signal again: A7 inside its spectral context, Warby's
group consensus, A7-confirmed RMS and, when a trained model is given, the ML filter.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from spindlebench.detectors import DETECTORS, PRIMARY, Detector, confirm, consensus_events
from spindlebench.events import restrict_to_mask
from spindlebench.ml.filter import FilteredDetector
from spindlebench.recording import Recording
from spindlebench.staging import NREM

BASE = ("rms", "rms_moelle2011", "rms_warby", "dual_threshold", "dual_threshold_nir", "yasa", "a7")
DERIVED = ("a7_context", "consensus", "rms_a7")
FILTERED = "filtered"
FACTORS = (0.8, 1.2)
SEPARATOR = "@"


def scaled_name(name: str, factor: float) -> str:
    return f"{name}{SEPARATOR}{factor:g}"


def split_variant(variant: str) -> tuple[str, float]:
    """Detector name and threshold factor of a variant name such as 'rms@0.8'."""
    name, _, factor = variant.partition(SEPARATOR)
    return name, float(factor) if factor else 1.0


def detection_plan(
    base: Sequence[str] = BASE,
    factors: Sequence[float] = FACTORS,
    scaled: Sequence[str] = PRIMARY,
) -> dict[str, Detector]:
    """Detectors to run on the signal, keyed by variant name."""
    plan = {name: DETECTORS[name] for name in base}
    for name in scaled:
        for factor in factors:
            plan[scaled_name(name, factor)] = DETECTORS[name].scaled(factor)
    return plan


def run_plan(
    recording: Recording, plan: Mapping[str, Detector], stages=NREM
) -> dict[str, pd.DataFrame]:
    return {name: detector.detect_recording(recording, stages) for name, detector in plan.items()}


def derive(
    detections: Mapping[str, pd.DataFrame],
    recording: Recording,
    filter_detector: FilteredDetector | None = None,
    stages=NREM,
) -> dict[str, pd.DataFrame]:
    """Derived variants from the base tables of one recording.

    A night in which A7 finds nothing comes back as a bare event table without A7's own
    columns, so its context subset is empty rather than looked up.
    """
    a7 = detections["a7"]
    combined = consensus_events(
        [detections[name] for name in PRIMARY], recording.n_samples, recording.sf, 0.5
    )
    if "in_context" in a7:
        in_context = a7["in_context"].astype(bool)
    else:
        in_context = pd.Series(False, index=a7.index)
    derived = {
        "a7_context": a7.loc[in_context].reset_index(drop=True),
        "consensus": restrict_to_mask(combined, recording.stage_mask(stages), recording.sf),
        "rms_a7": confirm(detections["rms"], a7),
    }
    if filter_detector is not None:
        derived[FILTERED] = filter_detector.apply(recording, detections, stages)
    return derived


def all_variants(
    recording: Recording,
    plan: Mapping[str, Detector],
    filter_detector: FilteredDetector | None = None,
    stages=NREM,
) -> dict[str, pd.DataFrame]:
    detections = run_plan(recording, plan, stages)
    detections.update(derive(detections, recording, filter_detector, stages))
    return detections
