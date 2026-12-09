"""Spindle detectors behind one interface: ``detector.detect(signal, sf, mask) -> events``."""

from spindlebench.detectors.a7 import A7Detector
from spindlebench.detectors.base import Detector
from spindlebench.detectors.confirmed import ConfirmedDetector, confirm
from spindlebench.detectors.consensus import ConsensusDetector, consensus_events, vote_fraction
from spindlebench.detectors.dual_threshold import DualThresholdDetector
from spindlebench.detectors.registry import (
    DESCRIPTIONS,
    DETECTORS,
    PRIMARY,
    consensus,
    get_detector,
    variant_name,
)
from spindlebench.detectors.rms import RMSDetector
from spindlebench.detectors.yasa_detector import YASADetector

__all__ = [
    "DESCRIPTIONS",
    "DETECTORS",
    "PRIMARY",
    "A7Detector",
    "ConfirmedDetector",
    "ConsensusDetector",
    "Detector",
    "DualThresholdDetector",
    "RMSDetector",
    "YASADetector",
    "confirm",
    "consensus",
    "consensus_events",
    "get_detector",
    "variant_name",
    "vote_fraction",
]
