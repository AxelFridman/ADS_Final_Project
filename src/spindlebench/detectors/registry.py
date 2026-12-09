"""Named detector configurations: the four primary detectors and their literature variants."""

from __future__ import annotations

from dataclasses import replace

from spindlebench.detectors.a7 import A7Detector
from spindlebench.detectors.base import Detector
from spindlebench.detectors.confirmed import ConfirmedDetector
from spindlebench.detectors.consensus import ConsensusDetector
from spindlebench.detectors.dual_threshold import DualThresholdDetector
from spindlebench.detectors.rms import RMSDetector
from spindlebench.detectors.yasa_detector import YASADetector

PRIMARY = ("rms", "dual_threshold", "yasa", "a7")

DETECTORS: dict[str, Detector] = {
    "rms": RMSDetector(),
    "rms_moelle2011": RMSDetector(band=(12.0, 15.0), duration=(0.5, 3.0)),
    "rms_warby": RMSDetector(
        band=(12.0, 15.0),
        rule="signal_sd",
        rms_window=0.1,
        smooth_window=None,
        duration=(0.3, 3.0),
    ),
    "dual_threshold": DualThresholdDetector(),
    "dual_threshold_nir": DualThresholdDetector(
        band=(9.2, 16.8), edge_k=1.0, merge_gap=1.0, filter_method="iir", filter_order=2
    ),
    "yasa": YASADetector(),
    "yasa_mask": YASADetector(stages=None),
    "a7": A7Detector(),
    "a7_context": A7Detector(context=True),
    "rms_a7": ConfirmedDetector(primary=RMSDetector(), confirmer=A7Detector()),
}

DESCRIPTIONS = {
    "rms": "Mölle 2002 as run in the pilot: 11-16 Hz, mean + 1.5 SD of the 0.2 s RMS, 0.5-2 s",
    "rms_moelle2011": "Wonambi's Moelle2011: 12-15 Hz, mean + 1.5 SD of the smoothed RMS, 0.5-3 s",
    "rms_warby": "Warby's a3: 12-15 Hz, 0.1 s RMS above 1.5 SD of the filtered signal, 0.3-3 s",
    "dual_threshold": "Pilot dual threshold: 11-16 Hz envelope, detect at 3 SD, edges at 0.5 SD",
    "dual_threshold_nir": "Nir 2011: 9.2-16.8 Hz envelope, 3 SD / 1 SD, events < 1 s apart merged",
    "yasa": "YASA 0.7 defaults with statistics over N1-N3",
    "yasa_mask": "YASA 0.7 defaults with statistics over the analysis stages",
    "a7": "A7 (Lacourse 2019) with its N2 baseline, context classifier off",
    "a7_context": "A7 keeping only detections inside the NREM spectral context",
    "rms_a7": "Pilot RMS events that overlap at least one A7 detection (A7-confirmed RMS)",
}


def get_detector(name: str, **overrides: object) -> Detector:
    """A registered detector, optionally with some fields replaced."""
    try:
        detector = DETECTORS[name]
    except KeyError:
        raise KeyError(f"unknown detector {name!r}; choose from {sorted(DETECTORS)}") from None
    return replace(detector, **overrides) if overrides else detector


def consensus(names: tuple[str, ...] = PRIMARY, threshold: float = 0.5) -> ConsensusDetector:
    """Warby's automated group consensus over registered detectors."""
    return ConsensusDetector(members=tuple(DETECTORS[name] for name in names), threshold=threshold)


def variant_name(name: str, **overrides: object) -> str:
    """Stable display name such as ``rms:k=2.0`` for a detector with replaced fields."""
    if not overrides:
        return name
    parts = ",".join(f"{key}={value}" for key, value in sorted(overrides.items()))
    return f"{name}:{parts}"
