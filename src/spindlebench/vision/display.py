"""How decisions move when only the display changes: gain (µV per division) and window length.

Nothing is retrained. Each excerpt's candidates are re-rendered (or, for the 1D network,
rescaled and re-cut) and judged by the model fitted without that excerpt, at that fold's
threshold, so every change in a decision comes from the display alone.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from spindlebench.vision import nets
from spindlebench.vision.compare import candidate_f1
from spindlebench.vision.experiment import flat, recording_windows
from spindlebench.vision.render import Display, render_many

GAINS = (0.5, 0.75, 1.0, 1.5, 2.0)
LENGTHS = (3.0, 5.0, 10.0)
REFERENCE = (1.0, 5.0)


def image_probabilities(
    windows: np.ndarray, frame: pd.DataFrame, models: Mapping[str, object], backbone, gain: float
) -> np.ndarray:
    """Held-out probabilities of a frozen-backbone logistic model at one display gain."""
    features = nets.embed(render_many(windows, Display(gain=gain)), backbone)
    columns = [f"emb_{i}" for i in range(features.shape[1])]
    x = pd.DataFrame(features, columns=columns)
    out = np.full(len(frame), np.nan)
    for held_out, model in models.items():
        rows = (frame["recording"] == held_out).to_numpy()
        out[rows] = model.predict_proba(x[rows])[:, 1]
    return out


def signal_probabilities(
    windows: np.ndarray, frame: pd.DataFrame, models: Mapping[str, object], gain: float
) -> np.ndarray:
    """Held-out probabilities of a fitted 1D network with its input scaled by `gain`."""
    x = flat(windows)
    out = np.full(len(frame), np.nan)
    for held_out, model in models.items():
        rows = (frame["recording"] == held_out).to_numpy()
        out[rows] = model.predict_proba(x[rows], display=Display(gain=gain))[:, 1]
    return out


def display_sweep(
    recordings,
    predictions: Mapping[str, pd.DataFrame],
    models: Mapping[str, Mapping[str, object]],
    backbones: Mapping[str, object],
    gains: Sequence[float] = GAINS,
    lengths: Sequence[float] = LENGTHS,
) -> pd.DataFrame:
    """Probability and keep decision of every candidate, per model, gain and window length.

    `backbones` names the image models (frozen backbone per name); every other model in
    `models` is treated as a 1D network.
    """
    frames = []
    base = next(iter(predictions.values()))
    candidates = base[["recording", "start", "end", "label"]]
    for length in lengths:
        windows = recording_windows(recordings, candidates, length)
        for gain in gains:
            for name, fold_models in models.items():
                if name in backbones:
                    p = image_probabilities(windows, candidates, fold_models, backbones[name], gain)
                else:
                    p = signal_probabilities(windows, candidates, fold_models, gain)
                threshold = predictions[name]["threshold"].to_numpy()
                frames.append(
                    candidates.assign(
                        model=name,
                        gain=gain,
                        length=length,
                        probability=p,
                        threshold=threshold,
                        keep=p >= threshold,
                        reference_keep=predictions[name]["keep"].to_numpy(dtype=bool),
                    )
                )
    return pd.concat(frames, ignore_index=True)


def flip_summary(sweep: pd.DataFrame, missed: Mapping[str, int]) -> pd.DataFrame:
    """Per model and display: share of decisions that differ from the reference display and F1."""
    total = sum(missed.values())
    rows = []
    for (name, gain, length), part in sweep.groupby(["model", "gain", "length"], sort=False):
        keep = part["keep"].to_numpy(dtype=bool)
        rows.append(
            {
                "model": name,
                "gain": gain,
                "length": length,
                "flip_rate": float((keep != part["reference_keep"].to_numpy(dtype=bool)).mean()),
                "kept": int(keep.sum()),
                "f1": candidate_f1(keep, part["label"].to_numpy(dtype=bool), total),
            }
        )
    return pd.DataFrame(rows)
