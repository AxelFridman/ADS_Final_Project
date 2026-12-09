"""Synthetic sleep EEG with known spindles, confounders and a virtual drug trial."""

from spindlebench.simulation.background import (
    aperiodic_from_signal,
    band_noise,
    colored_noise,
    fit_aperiodic,
)
from spindlebench.simulation.confounders import ALPHA, K_COMPLEX, MUSCLE, BurstDistribution
from spindlebench.simulation.scenarios import SimulationConfig, simulate, spindle_snr_db
from spindlebench.simulation.spindles import SpindleDistribution, insert, place_events, waveform
from spindlebench.simulation.trial import (
    TrialDesign,
    operating_characteristics,
    paired_effects,
    replicate,
    run_trial,
)

__all__ = [
    "ALPHA",
    "K_COMPLEX",
    "MUSCLE",
    "BurstDistribution",
    "SimulationConfig",
    "SpindleDistribution",
    "TrialDesign",
    "aperiodic_from_signal",
    "band_noise",
    "colored_noise",
    "fit_aperiodic",
    "insert",
    "operating_characteristics",
    "paired_effects",
    "place_events",
    "replicate",
    "run_trial",
    "simulate",
    "spindle_snr_db",
    "waveform",
]
