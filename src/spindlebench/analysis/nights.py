"""Per-night summaries: spindles by sleep stage and the detector-free N2 power spectrum."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from spindlebench.dsp import band_power, welch_psd
from spindlebench.features import characterize
from spindlebench.recording import Recording
from spindlebench.simulation.background import fit_aperiodic
from spindlebench.staging import N2, NREM, UNKNOWN

STAGE_SETS: dict[str, tuple[str, ...]] = {"N2": (N2,), "NREM": NREM}
SPECTRAL_BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 11.0),
    "sigma": (11.0, 16.0),
    "beta": (16.0, 30.0),
}
TOTAL_BAND = (0.5, 30.0)
EVENT_MEANS = ("duration", "amplitude", "frequency", "oscillations", "sigma_rms")


def event_stages(events: pd.DataFrame, recording: Recording) -> np.ndarray:
    """Stage label at each event's midpoint (UNK outside the hypnogram)."""
    labels = np.full(len(events), UNKNOWN, dtype=object)
    hypnogram = recording.hypnogram
    if hypnogram is None or len(events) == 0:
        return labels
    middle = (events["start"].to_numpy() + events["end"].to_numpy()) / 2.0
    index = np.floor((middle - hypnogram.onset) / hypnogram.epoch_length).astype(np.int64)
    valid = (index >= 0) & (index < hypnogram.n_epochs)
    labels[valid] = hypnogram.stages[index[valid]]
    return labels


def describe_events(
    events: pd.DataFrame, recording: Recording, sigma: np.ndarray | None = None
) -> pd.DataFrame:
    """Events with their stage and the same Warby characteristics for every detector.

    Pass the recording's 11-16 Hz signal as `sigma` to reuse it across event tables.
    """
    described = events[["start", "end", "duration"]].reset_index(drop=True)
    described["stage"] = event_stages(described, recording)
    characteristics = characterize(described, recording.signal, recording.sf, sigma)
    return described.join(characteristics)


def night_summary(
    described: pd.DataFrame,
    recording: Recording,
    stage_sets: Mapping[str, Sequence[str]] = STAGE_SETS,
) -> pd.DataFrame:
    """Minutes, count, density per minute and mean characteristics for each stage set."""
    rows = []
    for name, stages in stage_sets.items():
        minutes = recording.stage_minutes(stages)
        selected = described.loc[described["stage"].isin(list(stages))]
        row = {
            "stage_set": name,
            "minutes": minutes,
            "count": len(selected),
            "density": len(selected) / minutes if minutes > 0 else np.nan,
        }
        for column in EVENT_MEANS:
            row[column] = float(selected[column].mean()) if len(selected) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def stage_spectrum(
    recording: Recording,
    stages: Sequence[str] = (N2,),
    segment: float = 4.0,
    average: str = "median",
) -> tuple[np.ndarray, np.ndarray]:
    """Welch spectrum over segments that lie entirely inside `stages`."""
    return welch_psd(recording.signal, recording.sf, segment, recording.stage_mask(stages), average)


def spectral_summary(
    freqs: np.ndarray,
    psd: np.ndarray,
    bands: Mapping[str, tuple[float, float]] = SPECTRAL_BANDS,
    total: tuple[float, float] = TOTAL_BAND,
) -> dict[str, float]:
    """Absolute and relative band powers, the aperiodic exponent and the sigma peak above it.

    The sigma peak is the largest excess of log10 power over the fitted 1/f line inside
    11-16 Hz: oscillatory sigma activity that no detector threshold has touched.
    """
    total_power = band_power(freqs, psd, total)
    summary: dict[str, float] = {"total_power": total_power}
    for name, band in bands.items():
        power = band_power(freqs, psd, band)
        summary[f"abs_{name}"] = power
        summary[f"rel_{name}"] = power / total_power if total_power > 0 else np.nan
    exponent, offset = fit_aperiodic(freqs, psd)
    sigma = (freqs >= 11.0) & (freqs <= 16.0)
    residual = np.log10(psd[sigma]) - (offset - exponent * np.log10(freqs[sigma]))
    summary["aperiodic_exponent"] = exponent
    summary["sigma_peak_frequency"] = float(freqs[sigma][np.argmax(residual)])
    summary["sigma_peak_height"] = float(residual.max())
    return summary
