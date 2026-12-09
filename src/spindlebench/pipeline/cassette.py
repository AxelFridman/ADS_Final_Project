"""Sleep-EDF cassette: drug-free home nights of 78 healthy adults aged 25-101.

Each night gets the same processing as a telemetry night, without the threshold-scaled
variants. Two nights per subject give every variant's night-to-night reliability, the noise
that a single-night drug comparison has to exceed, and the age range gives a positive
control, since spindle density falls with age.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from spindlebench.analysis import age_trend, reliability_table
from spindlebench.datasets import sleep_edf
from spindlebench.pipeline.expert import model_path
from spindlebench.pipeline.store import read_table, write_table
from spindlebench.pipeline.temazepam import collect_nights, process_night, sleep_edf_dir

STUDY = "cassette"
CHANNELS = ("EEG Fpz-Cz",)
DIMENSIONS = ("variant", "detector", "factor", "channel", "stage_set")


def cassette_dir() -> Path:
    return sleep_edf_dir(STUDY)


def run_cassette(
    channels: Sequence[str] = CHANNELS,
    workers: int = 4,
    refresh: bool = False,
    filter_path: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Process every cassette night of every channel and write the cohort-level tables."""
    records = sleep_edf.list_cassette_records()
    filter_path = filter_path if filter_path is not None else model_path()
    Parallel(n_jobs=workers)(
        delayed(process_night)(record, channel, (), filter_path, refresh)
        for channel in channels
        for record in records["record"]
    )
    return collect_cassette(channels, records)


def collect_cassette(
    channels: Sequence[str] = CHANNELS, records: pd.DataFrame | None = None
) -> dict[str, pd.DataFrame]:
    """Join the cached cassette nights with age and sex and write them."""
    records = records if records is not None else sleep_edf.list_cassette_records()
    return collect_nights(channels, records, STUDY)


def load_cassette(
    names: Sequence[str] = ("nights", "spectral", "hypnograms", "spectra"),
) -> dict[str, pd.DataFrame]:
    return {name: read_table(cassette_dir() / f"{name}.csv") for name in names}


def cassette_reliability(
    nights: pd.DataFrame, value: str = "density", dimensions: Sequence[str] = DIMENSIONS
) -> dict[str, pd.DataFrame]:
    """Night-to-night reliability and the sex-adjusted age trend of `value`, per variant."""
    tables = {
        "reliability": reliability_table(nights, value, by=list(dimensions)),
        "age_trend": age_trend(nights, value, by=list(dimensions), covariates=("sex",)),
    }
    for name, frame in tables.items():
        write_table(frame, cassette_dir() / f"{name}_{value}.csv")
    return tables
