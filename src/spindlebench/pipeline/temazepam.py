"""Sleep-EDF nights: every variant on each night, summarised per night, stage set and channel.

Each night is processed once per channel and cached: its event tables, the per-variant
summary, the N2 spectrum and its hypnogram. Nights run in parallel processes and a crashed
or interrupted run resumes where it stopped, because a night's summary is written last.
The 44 telemetry nights feed the temazepam analysis; cassette nights are cached in a
folder of their own, so the two studies never mix.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from spindlebench.analysis import (
    describe_events,
    night_summary,
    run_multiverse,
    spectral_summary,
    stage_spectrum,
    subject_sets,
)
from spindlebench.datasets import sleep_edf
from spindlebench.dsp import bandpass
from spindlebench.features import SIGMA_BAND
from spindlebench.pipeline.expert import model_path
from spindlebench.pipeline.store import read_object, read_table, results_path, slug, write_table
from spindlebench.pipeline.variants import FACTORS, all_variants, detection_plan, split_variant
from spindlebench.staging import N2

CHANNELS = sleep_edf.CHANNELS
RECORD_COLUMNS = ["record", "subject", "night", "condition", "age", "sex"]
MULTIVERSE_DIMENSIONS = ("detector", "factor", "channel", "stage_set")
STUDY_FOLDERS = {"telemetry": "sleep-edf", "cassette": "sleep-edf-cassette"}


def sleep_edf_dir(study: str = "telemetry") -> Path:
    return results_path(STUDY_FOLDERS[study])


def channel_dir(channel: str, study: str = "telemetry") -> Path:
    return sleep_edf_dir(study) / slug(channel.removeprefix("EEG "))


def process_night(
    record: str,
    channel: str,
    factors: Sequence[float] = FACTORS,
    filter_path: Path | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """All variants on one night and channel; returns (and caches) the night summaries."""
    folder = channel_dir(channel, sleep_edf.study_of(record))
    summary_path = folder / "nights" / f"{record}.csv"
    if summary_path.exists() and not refresh:
        return read_table(summary_path)
    recording = sleep_edf.load_night(record, channel)
    model = read_object(filter_path) if filter_path is not None and filter_path.exists() else None
    detections = all_variants(recording, detection_plan(factors=factors), model)
    sigma = bandpass(recording.signal, recording.sf, *SIGMA_BAND)
    summaries = []
    for variant, events in detections.items():
        described = describe_events(events, recording, sigma)
        write_table(described, folder / "events" / slug(variant) / f"{record}.csv.gz")
        summary = night_summary(described, recording)
        name, factor = split_variant(variant)
        summary.insert(0, "variant", variant)
        summary.insert(1, "detector", name)
        summary.insert(2, "factor", factor)
        summaries.append(summary)
    freqs, psd = stage_spectrum(recording, (N2,))
    write_table(
        pd.DataFrame({"frequency": freqs, "psd": psd}), folder / "spectra" / f"{record}.csv"
    )
    spectral = pd.DataFrame(
        [{"record": record, "channel": channel, **spectral_summary(freqs, psd)}]
    )
    write_table(spectral, folder / "spectral" / f"{record}.csv")
    stages = recording.hypnogram.summary().to_frame().T.reset_index(drop=True)
    stages.insert(0, "record", record)
    write_table(stages, folder / "hypnograms" / f"{record}.csv")
    nights = pd.concat(summaries, ignore_index=True)
    nights.insert(0, "record", record)
    nights.insert(1, "channel", channel)
    write_table(nights, summary_path)
    return nights


def _collect(channels: Sequence[str], kind: str, study: str = "telemetry") -> pd.DataFrame:
    frames = []
    for channel in channels:
        files = sorted((channel_dir(channel, study) / kind).glob("*.csv"))
        frames += [read_table(path).assign(channel=channel) for path in files]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run_temazepam(
    channels: Sequence[str] = CHANNELS,
    factors: Sequence[float] = FACTORS,
    workers: int = 4,
    refresh: bool = False,
    filter_path: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Process every night of every channel and write the cohort-level tables."""
    records = sleep_edf.list_records()
    filter_path = filter_path if filter_path is not None else model_path()
    Parallel(n_jobs=workers)(
        delayed(process_night)(record, channel, tuple(factors), filter_path, refresh)
        for channel in channels
        for record in records["record"]
    )
    return collect_temazepam(channels, records)


def collect_nights(
    channels: Sequence[str], records: pd.DataFrame, study: str = "telemetry"
) -> dict[str, pd.DataFrame]:
    """Join one study's cached per-night tables with its subject table and write them."""
    meta = records[RECORD_COLUMNS]
    tables = {
        "nights": _collect(channels, "nights", study),
        "spectral": _collect(channels, "spectral", study),
        "hypnograms": _collect(channels[:1], "hypnograms", study).drop(columns="channel"),
    }
    spectra = []
    for channel in channels:
        for path in sorted((channel_dir(channel, study) / "spectra").glob("*.csv")):
            spectra.append(read_table(path).assign(record=path.stem, channel=channel))
    tables["spectra"] = pd.concat(spectra, ignore_index=True)
    tables = {name: meta.merge(frame, on="record") for name, frame in tables.items()}
    for name, frame in tables.items():
        write_table(frame, sleep_edf_dir(study) / f"{name}.csv")
    return tables


def collect_temazepam(
    channels: Sequence[str] = CHANNELS, records: pd.DataFrame | None = None
) -> dict[str, pd.DataFrame]:
    """Join the cached telemetry nights with the subject table and write them."""
    records = records if records is not None else sleep_edf.list_records()
    return collect_nights(channels, records, "telemetry")


def load_temazepam(names: Sequence[str] = ("nights", "spectral", "hypnograms", "spectra")):
    return {name: read_table(sleep_edf_dir() / f"{name}.csv") for name in names}


def temazepam_multiverse(
    nights: pd.DataFrame,
    records: pd.DataFrame | None = None,
    value: str = "density",
    dimensions: Sequence[str] = MULTIVERSE_DIMENSIONS,
    **options,
) -> pd.DataFrame:
    """The paired drug effect for every variant, channel, stage set and subject set."""
    records = records if records is not None else sleep_edf.list_records()
    results = run_multiverse(nights, list(dimensions), value, subject_sets(records), **options)
    write_table(results, sleep_edf_dir() / f"multiverse_{value}.csv")
    return results
