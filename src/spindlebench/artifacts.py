"""Epoch-level artifact rejection.

Electrode pops and movement bursts reach thousands of microvolts. A detector whose threshold
is a night-level mean and SD then sets it far above every spindle and finds almost nothing.
An epoch is rejected when its log standard deviation lies more than `z` robust SDs (scaled
MAD) from the median sleep epoch, in either direction so that flat lines go too, or when any
sample exceeds `ceiling` microvolts. Rejected epochs are relabelled UNK, so stage masks,
detector thresholds and minutes of sleep all skip them.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from spindlebench.recording import Recording
from spindlebench.staging import N1, N2, N3, REM, UNKNOWN, Hypnogram

ASLEEP = (N1, N2, N3, REM)
Z_LIMIT = 4.0
CEILING = 500.0
MAD_SCALE = 1.4826
MIN_EPOCHS = 20


def epoch_statistics(recording: Recording) -> pd.DataFrame:
    """Stage, standard deviation and peak absolute amplitude of every hypnogram epoch.

    Epochs that run past the end of the signal get NaN statistics.
    """
    hypnogram = recording.hypnogram
    if hypnogram is None:
        raise ValueError("artifact rejection needs a hypnogram")
    size = round(hypnogram.epoch_length * recording.sf)
    starts = np.round(hypnogram.epoch_onsets() * recording.sf).astype(np.int64)
    complete = (starts >= 0) & (starts + size <= recording.n_samples)
    sd = np.full(hypnogram.n_epochs, np.nan)
    peak = np.full(hypnogram.n_epochs, np.nan)
    if complete.any():
        index = starts[complete, None] + np.arange(size)[None, :]
        epochs = recording.signal[index]
        sd[complete] = epochs.std(axis=1)
        peak[complete] = np.abs(epochs).max(axis=1)
    return pd.DataFrame({"stage": hypnogram.stages, "sd": sd, "peak": peak})


def artifact_epochs(
    recording: Recording, z: float = Z_LIMIT, ceiling: float = CEILING
) -> np.ndarray:
    """One flag per hypnogram epoch: True where the epoch is rejected."""
    stats = epoch_statistics(recording)
    with np.errstate(divide="ignore"):
        log_sd = np.log(stats["sd"].to_numpy())
    peak = stats["peak"].to_numpy()
    flags = np.nan_to_num(peak, nan=0.0) > ceiling
    reference = np.isin(stats["stage"], ASLEEP) & np.isfinite(log_sd) & ~flags
    if reference.sum() < MIN_EPOCHS:
        return flags
    center = np.median(log_sd[reference])
    spread = MAD_SCALE * np.median(np.abs(log_sd[reference] - center))
    if spread > 0:
        with np.errstate(invalid="ignore"):
            outlying = np.abs(log_sd - center) > z * spread
        flags |= outlying & ~np.isnan(log_sd)
    return flags


def reject_artifacts(
    recording: Recording, z: float = Z_LIMIT, ceiling: float = CEILING
) -> Recording:
    """Copy whose artifact epochs are relabelled UNK; `meta` counts them per original stage."""
    flags = artifact_epochs(recording, z, ceiling)
    hypnogram = recording.hypnogram
    stages = hypnogram.stages.copy()
    rejected = pd.Series(stages[flags]).value_counts().to_dict()
    stages[flags] = UNKNOWN
    return replace(
        recording,
        hypnogram=Hypnogram(stages, hypnogram.epoch_length, hypnogram.onset),
        meta={**recording.meta, "rejected_epochs": {str(k): int(v) for k, v in rejected.items()}},
    )
