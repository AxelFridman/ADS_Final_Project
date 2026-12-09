"""A virtual crossover drug trial with known effects, to measure each detector's power and bias."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy import stats

from spindlebench.detectors.base import Detector
from spindlebench.simulation.scenarios import SimulationConfig, simulate
from spindlebench.staging import N2


@dataclass(frozen=True)
class TrialDesign:
    """Paired placebo/drug nights for `n_subjects` simulated people.

    Subjects differ in spindle density, amplitude and background level. On the drug night the
    true spindle density is multiplied by ``1 + density_effect``, spindle amplitude by
    ``1 + amplitude_effect``, and ``beta_rms`` / ``sigma_rms`` microvolts of 16-30 Hz and
    11-16 Hz background are added (a benzodiazepine-like spectral change without spindles).
    """

    n_subjects: int = 22
    duration: float = 600.0
    density_effect: float = 0.0
    amplitude_effect: float = 0.0
    beta_rms: float = 0.0
    sigma_rms: float = 0.0
    density_sd: float = 0.6
    amplitude_sd: float = 0.2
    background_sd: float = 0.15
    base: SimulationConfig = field(default_factory=SimulationConfig)

    def subject_configs(
        self, rng: np.random.Generator
    ) -> list[tuple[SimulationConfig, SimulationConfig]]:
        base = replace(self.base, duration=self.duration)
        pairs = []
        for _ in range(self.n_subjects):
            density = max(0.3, rng.normal(base.spindles.density, self.density_sd))
            amplitude = base.spindles.amplitude_mean * max(0.3, rng.normal(1.0, self.amplitude_sd))
            level = base.background_rms * max(0.5, rng.normal(1.0, self.background_sd))
            placebo = replace(base, background_rms=level).with_spindles(
                density=density, amplitude_mean=amplitude
            )
            drug = replace(
                placebo,
                beta_rms=placebo.beta_rms + self.beta_rms,
                sigma_rms=placebo.sigma_rms + self.sigma_rms,
            ).with_spindles(
                density=density * (1.0 + self.density_effect),
                amplitude_mean=amplitude * (1.0 + self.amplitude_effect),
            )
            pairs.append((placebo, drug))
        return pairs


def run_trial(
    design: TrialDesign,
    detectors: Mapping[str, Detector],
    seed: int = 0,
) -> pd.DataFrame:
    """Simulate every subject's two nights and count detections; one row per night and detector."""
    rng = np.random.default_rng(seed)
    rows = []
    for subject, pair in enumerate(design.subject_configs(rng)):
        for condition, config in zip(("placebo", "drug"), pair, strict=True):
            recording = simulate(config, rng)
            minutes = recording.duration / 60.0
            true_count = len(recording.annotations["truth"])
            for name, detector in detectors.items():
                count = len(detector.detect_recording(recording, (N2,)))
                rows.append(
                    {
                        "subject": subject,
                        "condition": condition,
                        "detector": name,
                        "count": count,
                        "density": count / minutes,
                        "true_density": true_count / minutes,
                    }
                )
            rows.append(
                {
                    "subject": subject,
                    "condition": condition,
                    "detector": "truth",
                    "count": true_count,
                    "density": true_count / minutes,
                    "true_density": true_count / minutes,
                }
            )
    return pd.DataFrame(rows)


def paired_effects(nights: pd.DataFrame) -> pd.DataFrame:
    """Per detector: drug-minus-placebo density change, Wilcoxon p-value and sign count."""
    wide = nights.pivot_table(
        index=["detector", "subject"], columns="condition", values="density"
    ).reset_index()
    rows = []
    for name, group in wide.groupby("detector", sort=False):
        change = (group["drug"] - group["placebo"]).to_numpy()
        relative = change / group["placebo"].replace(0, np.nan).to_numpy()
        p = float(stats.wilcoxon(change).pvalue) if np.any(change != 0) else 1.0
        rows.append(
            {
                "detector": name,
                "mean_change": float(np.mean(change)),
                "median_relative_change": float(np.nanmedian(relative)),
                "n_increase": int(np.sum(change > 0)),
                "n_subjects": int(change.size),
                "p_wilcoxon": float(p),
            }
        )
    return pd.DataFrame(rows)


def replicate(
    design: TrialDesign,
    detectors: Mapping[str, Detector],
    n_trials: int,
    seed: int = 0,
) -> pd.DataFrame:
    """Repeat the trial; one row per trial and detector with its estimated effect and p-value."""
    frames = []
    for trial in range(n_trials):
        effects = paired_effects(run_trial(design, detectors, seed + trial))
        effects.insert(0, "trial", trial)
        frames.append(effects)
    return pd.concat(frames, ignore_index=True)


def operating_characteristics(replicates: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Rejection rate (power, or type-I error under the null) and effect estimates per detector."""
    grouped = replicates.groupby("detector", sort=False)
    return pd.DataFrame(
        {
            "rejection_rate": grouped["p_wilcoxon"].apply(lambda p: float(np.mean(p < alpha))),
            "mean_change": grouped["mean_change"].mean(),
            "median_relative_change": grouped["median_relative_change"].median(),
            "trials": grouped.size(),
        }
    ).reset_index()
