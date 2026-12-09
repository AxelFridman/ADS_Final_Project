"""One detector's events kept only where another detector agrees (e.g. RMS confirmed by A7)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import pandas as pd

from spindlebench.detectors.a7 import A7Detector
from spindlebench.detectors.base import Detector
from spindlebench.detectors.rms import RMSDetector
from spindlebench.events import overlaps_any
from spindlebench.recording import Recording
from spindlebench.staging import NREM


def confirm(events: pd.DataFrame, confirmations: pd.DataFrame) -> pd.DataFrame:
    """Events that overlap at least one confirming event."""
    return events.loc[overlaps_any(events, confirmations)].reset_index(drop=True)


@dataclass(frozen=True)
class ConfirmedDetector(Detector):
    """Events of `primary` that overlap any event of `confirmer`; each keeps its own baseline."""

    primary: Detector = field(default_factory=RMSDetector)
    confirmer: Detector = field(default_factory=A7Detector)

    family: ClassVar[str] = "confirmed"

    def _detect(self, signal: np.ndarray, sf: float, baseline: np.ndarray) -> pd.DataFrame:
        events = self.primary.detect(signal, sf, baseline=baseline)
        return confirm(events, self.confirmer.detect(signal, sf, baseline=baseline))

    def detect_recording(
        self, recording: Recording, stages: str | Iterable[str] | None = NREM
    ) -> pd.DataFrame:
        events = self.primary.detect_recording(recording, stages)
        return confirm(events, self.confirmer.detect_recording(recording, stages))
