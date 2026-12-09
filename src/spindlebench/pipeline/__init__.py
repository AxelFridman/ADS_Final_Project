"""Cached end-to-end runs: DREAMS benchmark, Sleep-EDF telemetry and cassette nights, simulations."""

from spindlebench.pipeline.cassette import (
    cassette_reliability,
    collect_cassette,
    load_cassette,
    run_cassette,
)
from spindlebench.pipeline.expert import (
    FILTER_MODEL,
    filter_features,
    load_expert_results,
    model_path,
    run_expert_benchmark,
    run_threshold_sweeps,
)
from spindlebench.pipeline.simulated import (
    AMPLITUDES,
    CONFOUNDERS,
    TRIAL_DESIGNS,
    load_simulation_results,
    run_simulation_benchmark,
    run_virtual_trials,
)
from spindlebench.pipeline.store import read_table, results_path, slug, write_table
from spindlebench.pipeline.temazepam import (
    collect_temazepam,
    load_temazepam,
    process_night,
    run_temazepam,
    temazepam_multiverse,
)
from spindlebench.pipeline.variants import (
    BASE,
    DERIVED,
    FACTORS,
    FILTERED,
    all_variants,
    derive,
    detection_plan,
    scaled_name,
    split_variant,
)

__all__ = [
    "AMPLITUDES",
    "BASE",
    "CONFOUNDERS",
    "DERIVED",
    "FACTORS",
    "FILTERED",
    "FILTER_MODEL",
    "TRIAL_DESIGNS",
    "all_variants",
    "cassette_reliability",
    "collect_cassette",
    "collect_temazepam",
    "derive",
    "detection_plan",
    "filter_features",
    "load_cassette",
    "load_expert_results",
    "load_simulation_results",
    "load_temazepam",
    "model_path",
    "process_night",
    "read_table",
    "results_path",
    "run_cassette",
    "run_expert_benchmark",
    "run_simulation_benchmark",
    "run_temazepam",
    "run_threshold_sweeps",
    "run_virtual_trials",
    "scaled_name",
    "slug",
    "split_variant",
    "temazepam_multiverse",
    "write_table",
]
