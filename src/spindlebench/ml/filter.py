"""A detector that runs several detectors and keeps the candidates a trained classifier accepts."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.base import clone

from spindlebench.detectors.base import Detector
from spindlebench.detectors.registry import PRIMARY, get_detector
from spindlebench.events import make_events, restrict_to_mask
from spindlebench.ml.candidates import candidates_for
from spindlebench.ml.dataset import candidate_features
from spindlebench.ml.models import best_threshold, make_model, out_of_fold
from spindlebench.recording import Recording
from spindlebench.staging import N2, NREM


@dataclass(frozen=True)
class FilteredDetector(Detector):
    """Candidates from `detectors` (or only `base`'s events), kept when P(spindle) >= threshold."""

    model: Any = field(default=None, compare=False, repr=False)
    features: tuple[str, ...] = ()
    threshold: float = 0.5
    detectors: tuple[str, ...] = PRIMARY
    base: str | None = None

    family: ClassVar[str] = "filtered"

    @classmethod
    def train(
        cls,
        frame: pd.DataFrame,
        features: Sequence[str],
        model: str = "forest",
        missed: Mapping[str, int] | None = None,
        threshold: float | None = None,
        detectors: Sequence[str] = PRIMARY,
        base: str | None = None,
        inner_splits: int = 3,
        seed: int = 0,
    ) -> FilteredDetector:
        """Fit on every labelled candidate; the threshold comes from out-of-fold probabilities."""
        x = frame[list(features)]
        y = frame["label"].to_numpy(dtype=int)
        if np.unique(y).size < 2:
            raise ValueError("training needs both spindle and non-spindle candidates")
        estimator = make_model(model, seed)
        if threshold is None:
            probability = out_of_fold(estimator, x, y, frame["recording"].to_numpy(), inner_splits)
            threshold = best_threshold(probability, y, sum((missed or {}).values()))
        return cls(
            model=clone(estimator).fit(x, y),
            features=tuple(features),
            threshold=float(threshold),
            detectors=tuple(detectors),
            base=base,
        )

    def members(self) -> dict[str, Detector]:
        return {name: get_detector(name) for name in self.detectors}

    def score(
        self,
        detections: Mapping[str, pd.DataFrame],
        signal: np.ndarray,
        sf: float,
        a7_baseline: np.ndarray,
    ) -> pd.DataFrame:
        """Every candidate with its features and the classifier's probability."""
        if self.model is None:
            raise ValueError(
                "this FilteredDetector has no fitted model; use FilteredDetector.train"
            )
        frame = candidate_features(candidates_for(detections, self.base), signal, sf, a7_baseline)
        frame["probability"] = (
            self.model.predict_proba(frame[list(self.features)])[:, 1] if len(frame) else []
        )
        return frame

    def accept(self, scored: pd.DataFrame) -> pd.DataFrame:
        kept = scored.loc[scored["probability"] >= self.threshold]
        return make_events(
            kept["start"].to_numpy(),
            kept["end"].to_numpy(),
            probability=kept["probability"].to_numpy(),
            n_votes=kept["n_votes"].to_numpy(),
        )

    def apply(
        self,
        recording: Recording,
        detections: Mapping[str, pd.DataFrame],
        stages: str | Iterable[str] | None = NREM,
    ) -> pd.DataFrame:
        """Filter precomputed detections of `recording` (keyed like `detectors`)."""
        scored = self.score(
            {name: detections[name] for name in self.detectors},
            recording.signal,
            recording.sf,
            recording.stage_mask(N2),
        )
        return restrict_to_mask(self.accept(scored), recording.stage_mask(stages), recording.sf)

    def detect_recording(
        self, recording: Recording, stages: str | Iterable[str] | None = NREM
    ) -> pd.DataFrame:
        detections = {
            name: detector.detect_recording(recording, stages)
            for name, detector in self.members().items()
        }
        return self.apply(recording, detections, stages)

    def _detect(self, signal: np.ndarray, sf: float, baseline: np.ndarray) -> pd.DataFrame:
        detections = {
            name: detector.detect(signal, sf, baseline=baseline)
            for name, detector in self.members().items()
        }
        return self.accept(self.score(detections, signal, sf, baseline))
