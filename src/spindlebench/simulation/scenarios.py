"""Simulated N2 recordings with known spindles, optional confounders and background changes."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from spindlebench.dsp import bandpass
from spindlebench.recording import Recording
from spindlebench.simulation.background import band_noise, colored_noise
from spindlebench.simulation.confounders import (
    BurstDistribution,
    add_alpha_bursts,
    add_k_complexes,
    add_muscle_bursts,
)
from spindlebench.simulation.spindles import SpindleDistribution, insert
from spindlebench.staging import N2, Hypnogram

SIGMA_BAND = (11.0, 16.0)


@dataclass(frozen=True)
class SimulationConfig:
    """Everything that defines one simulated stretch of N2 sleep.

    The background is 1/f^exponent noise above 0.3 Hz; ``slow_rms``, ``beta_rms`` and
    ``sigma_rms`` add band-limited noise in 0.5-2, 16-30 and 11-16 Hz (the last one is tonic
    sigma activity, i.e. small unmarked spindles, without adding countable spindles).

    Defaults are calibrated to DREAMS N2: aperiodic exponent 2.4-2.8, broadband SD 15-24 uV
    and an 11-16 Hz SD of 3.4-5.2 uV between expert-marked spindles.
    """

    duration: float = 600.0
    sf: float = 100.0
    exponent: float = 2.5
    background_rms: float = 20.0
    slow_rms: float = 0.0
    beta_rms: float = 0.0
    sigma_rms: float = 3.5
    spindles: SpindleDistribution = field(default_factory=SpindleDistribution)
    alpha: BurstDistribution | None = None
    muscle: BurstDistribution | None = None
    k_complex: BurstDistribution | None = None

    def with_spindles(self, **changes: object) -> SimulationConfig:
        return replace(self, spindles=replace(self.spindles, **changes))


def background(config: SimulationConfig, rng: np.random.Generator) -> np.ndarray:
    n = round(config.duration * config.sf)
    x = colored_noise(n, config.sf, config.exponent, rng, config.background_rms)
    for rms, band in (
        (config.slow_rms, (0.5, 2.0)),
        (config.beta_rms, (16.0, 30.0)),
        (config.sigma_rms, SIGMA_BAND),
    ):
        if rms:
            x += band_noise(n, config.sf, band, rng, rms)
    return x


def simulate(
    config: SimulationConfig | None = None, seed: int | np.random.Generator | None = None
) -> Recording:
    """One simulated recording: annotations hold the true spindles and every confounder."""
    config = config or SimulationConfig()
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    x = background(config, rng)
    sigma_rms = float(np.std(bandpass(x, config.sf, *SIGMA_BAND)))
    truth = config.spindles.sample(config.duration, rng)
    x = insert(x, config.sf, truth, rng, config.spindles.envelope, config.spindles.chirp)
    annotations = {"truth": truth}
    for name, distribution, add in (
        ("alpha", config.alpha, add_alpha_bursts),
        ("muscle", config.muscle, add_muscle_bursts),
        ("k_complex", config.k_complex, add_k_complexes),
    ):
        if distribution is not None:
            events = distribution.sample(config.duration, rng)
            x = add(x, config.sf, events, distribution.amplitude, rng)
            annotations[name] = events
    n_epochs = math.ceil(config.duration / 30.0)
    return Recording(
        id=f"sim-{seed}" if isinstance(seed, int) else "sim",
        signal=x,
        sf=config.sf,
        channel="simulated",
        hypnogram=Hypnogram(np.full(n_epochs, N2, dtype=object), 30.0),
        annotations=annotations,
        meta={"config": config, "background_sigma_rms": sigma_rms},
    )


def spindle_snr_db(amplitude: float, background_sigma_rms: float) -> float:
    """SNR of a Hann-shaped spindle: its RMS over its duration against the sigma-band background."""
    spindle_rms = amplitude / 2.0 * math.sqrt(3.0 / 8.0) / math.sqrt(2.0)
    return 20.0 * math.log10(spindle_rms / background_sigma_rms)
