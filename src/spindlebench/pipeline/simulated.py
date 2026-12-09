"""Simulated benchmarks: accuracy against known spindles, and virtual crossover drug trials.

The accuracy grid crosses spindle amplitude with confounders (alpha bursts, muscle bursts,
K-complexes) and records which confounder each false positive overlaps. The virtual trials
repeat a 22-subject crossover study under a null drug, a true density increase, a pure
amplitude increase and benzodiazepine-like background changes without any new spindle.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from spindlebench.detectors import DETECTORS
from spindlebench.evaluation.matching import match_events
from spindlebench.evaluation.metrics import matching_summary, timing_errors
from spindlebench.events import overlaps_any
from spindlebench.ml import truth_target
from spindlebench.pipeline.store import read_table, results_path, write_table
from spindlebench.pipeline.variants import all_variants, detection_plan
from spindlebench.simulation import (
    ALPHA,
    K_COMPLEX,
    MUSCLE,
    SimulationConfig,
    TrialDesign,
    operating_characteristics,
    paired_effects,
    run_trial,
    simulate,
)

AMPLITUDES = (10.0, 15.0, 20.0, 27.0, 35.0, 45.0)
CONFOUNDERS = {
    "none": {},
    "alpha": {"alpha": ALPHA},
    "muscle": {"muscle": MUSCLE},
    "k_complex": {"k_complex": K_COMPLEX},
    "all": {"alpha": ALPHA, "muscle": MUSCLE, "k_complex": K_COMPLEX},
}
CONFOUNDER_NAMES = ("alpha", "muscle", "k_complex")
TRIAL_DURATION = 300.0
TRIAL_DESIGNS = {
    "no effect": TrialDesign(duration=TRIAL_DURATION),
    "density +25%": TrialDesign(duration=TRIAL_DURATION, density_effect=0.25),
    "amplitude +25%": TrialDesign(duration=TRIAL_DURATION, amplitude_effect=0.25),
    "beta background": TrialDesign(duration=TRIAL_DURATION, beta_rms=3.0),
    "sigma background": TrialDesign(duration=TRIAL_DURATION, sigma_rms=2.0),
}
TRIAL_DETECTORS = ("rms", "dual_threshold", "yasa", "a7", "rms_a7", "a7_context")


def simulation_dir() -> Path:
    return results_path("simulation")


def benchmark_recording(
    amplitude: float, confounder: str, seed: int, duration: float = 600.0
) -> pd.DataFrame:
    """Every variant on one simulated recording, scored against its true spindles."""
    config = SimulationConfig(duration=duration, **CONFOUNDERS[confounder])
    recording = simulate(config.with_spindles(amplitude_mean=amplitude), seed)
    gold = truth_target(recording).events
    rows = []
    for variant, events in all_variants(recording, detection_plan(factors=())).items():
        matching = match_events(gold, events)
        row = {
            "amplitude": amplitude,
            "confounder": confounder,
            "seed": seed,
            "detector": variant,
            **matching_summary(matching),
            **timing_errors(matching, gold, events),
        }
        false = events.loc[~matching.detected_matched()]
        for name in CONFOUNDER_NAMES:
            bursts = recording.annotations.get(name)
            row[f"fp_{name}"] = int(overlaps_any(false, bursts).sum()) if bursts is not None else 0
        rows.append(row)
    return pd.DataFrame(rows)


def run_simulation_benchmark(
    amplitudes: Sequence[float] = AMPLITUDES,
    confounders: Sequence[str] = tuple(CONFOUNDERS),
    seeds: Sequence[int] = (0, 1, 2),
    duration: float = 600.0,
    workers: int = 4,
) -> pd.DataFrame:
    grid = list(itertools.product(amplitudes, confounders, seeds))
    frames = Parallel(n_jobs=workers)(
        delayed(benchmark_recording)(amplitude, confounder, 1000 * index + seed, duration)
        for index, (amplitude, confounder, seed) in enumerate(grid)
    )
    benchmark = pd.concat(frames, ignore_index=True)
    write_table(benchmark, simulation_dir() / "benchmark.csv")
    return benchmark


def trial_effects(
    name: str, design: TrialDesign, trial: int, detectors: Sequence[str] = TRIAL_DETECTORS
) -> pd.DataFrame:
    """One virtual trial: per detector, the paired change and its Wilcoxon p-value."""
    nights = run_trial(design, {d: DETECTORS[d] for d in detectors}, seed=trial)
    effects = paired_effects(nights)
    effects.insert(0, "trial", trial)
    effects.insert(0, "design", name)
    return effects


def run_virtual_trials(
    designs: Mapping[str, TrialDesign] | None = None,
    n_trials: int = 20,
    workers: int = 4,
    detectors: Sequence[str] = TRIAL_DETECTORS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replicated trials and, per design and detector, the rejection rate and mean effect."""
    designs = designs if designs is not None else TRIAL_DESIGNS
    frames = Parallel(n_jobs=workers)(
        delayed(trial_effects)(name, design, trial, tuple(detectors))
        for name, design in designs.items()
        for trial in range(n_trials)
    )
    replicates = pd.concat(frames, ignore_index=True)
    characteristics = pd.concat(
        [
            operating_characteristics(group.drop(columns="design")).assign(design=name)
            for name, group in replicates.groupby("design", sort=False)
        ],
        ignore_index=True,
    )
    write_table(replicates, simulation_dir() / "trials.csv")
    write_table(characteristics, simulation_dir() / "operating_characteristics.csv")
    return replicates, characteristics


def load_simulation_results(
    names: Sequence[str] = ("benchmark", "trials", "operating_characteristics"),
) -> dict[str, pd.DataFrame]:
    return {name: read_table(simulation_dir() / f"{name}.csv") for name in names}
