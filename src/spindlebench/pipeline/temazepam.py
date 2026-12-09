"""Sleep-EDF nights: every variant on each night, summarised per night, stage set and channel.

Each night is processed once per channel and cached: its event tables, the per-variant
summary, the N2 spectrum and its hypnogram. Nights run in parallel processes and a crashed
or interrupted run resumes where it stopped, because a night's summary is written last.
The 44 telemetry nights feed the temazepam analysis; cassette nights are cached in a
folder of their own, so the two studies never mix. A night runs with its artifacts kept or
rejected (`spindlebench.artifacts`); each choice has its own cache and becomes a column of
every table, so the multiverse can compare them.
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
from spindlebench.artifacts import reject_artifacts
from spindlebench.datasets import sleep_edf
from spindlebench.dsp import bandpass
from spindlebench.features import SIGMA_BAND
from spindlebench.pipeline.expert import model_path
from spindlebench.pipeline.store import read_object, read_table, results_path, slug, write_table
from spindlebench.pipeline.variants import FACTORS, all_variants, detection_plan, split_variant
from spindlebench.staging import N2

CHANNELS = sleep_edf.CHANNELS
RECORD_COLUMNS = ["record", "subject", "night", "condition", "age", "sex"]
MULTIVERSE_DIMENSIONS = ("detector", "factor", "channel", "stage_set", "artifacts")
STUDY_FOLDERS = {"telemetry": "sleep-edf", "cassette": "sleep-edf-cassette"}
ARTIFACT_MODES = ("kept", "rejected")


def sleep_edf_dir(study: str = "telemetry") -> Path:
    return results_path(STUDY_FOLDERS[study])


def channel_dir(channel: str, study: str = "telemetry", artifacts: str = "kept") -> Path:
    if artifacts not in ARTIFACT_MODES:
        raise ValueError(f"artifacts must be one of {ARTIFACT_MODES}")
    name = slug(channel.removeprefix("EEG "))
    return sleep_edf_dir(study) / (name if artifacts == "kept" else f"{name}-clean")


def process_night(
    record: str,
    channel: str,
    factors: Sequence[float] = FACTORS,
    filter_path: Path | None = None,
    refresh: bool = False,
    artifacts: str = "kept",
) -> pd.DataFrame:
    """All variants on one night and channel; returns (and caches) the night summaries."""
    folder = channel_dir(channel, sleep_edf.study_of(record), artifacts)
    summary_path = folder / "nights" / f"{record}.csv"
    if summary_path.exists() and not refresh:
        return read_table(summary_path)
    recording = sleep_edf.load_night(record, channel)
    stages = recording.hypnogram.summary().to_frame().T.reset_index(drop=True)
    stages.insert(0, "record", record)
    write_table(stages, folder / "hypnograms" / f"{record}.csv")
    if artifacts == "rejected":
        recording = reject_artifacts(recording)
        rejected = recording.meta["rejected_epochs"]
        table = pd.DataFrame(
            {"record": record, "stage": list(rejected), "epochs": list(rejected.values())}
        )
        write_table(table, folder / "rejected" / f"{record}.csv")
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
    nights = pd.concat(summaries, ignore_index=True)
    nights.insert(0, "record", record)
    nights.insert(1, "channel", channel)
    write_table(nights, summary_path)
    return nights


def _collect(
    channels: Sequence[str], kind: str, study: str = "telemetry", modes: Sequence[str] = ("kept",)
) -> pd.DataFrame:
    frames = []
    for mode in modes:
        for channel in channels:
            files = sorted((channel_dir(channel, study, mode) / kind).glob("*.csv"))
            frames += [read_table(path).assign(channel=channel, artifacts=mode) for path in files]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run_temazepam(
    channels: Sequence[str] = CHANNELS,
    factors: Sequence[float] = FACTORS,
    workers: int = 4,
    refresh: bool = False,
    filter_path: Path | None = None,
    artifacts: Sequence[str] = ARTIFACT_MODES,
) -> dict[str, pd.DataFrame]:
    """Process every night of every channel and write the cohort-level tables."""
    records = sleep_edf.list_records()
    filter_path = filter_path if filter_path is not None else model_path()
    Parallel(n_jobs=workers)(
        delayed(process_night)(record, channel, tuple(factors), filter_path, refresh, mode)
        for mode in artifacts
        for channel in channels
        for record in records["record"]
    )
    return collect_temazepam(channels, records, artifacts)


def collect_nights(
    channels: Sequence[str],
    records: pd.DataFrame,
    study: str = "telemetry",
    artifacts: Sequence[str] = ("kept",),
) -> dict[str, pd.DataFrame]:
    """Join one study's cached per-night tables with its subject table and write them.

    `hypnograms` holds the original scoring of the first channel; `rejected` counts the
    epochs that artifact rejection removed, per night, channel and stage. Tables with no
    cached night are left out.
    """
    meta = records[RECORD_COLUMNS]
    hypnograms = _collect(channels[:1], "hypnograms", study, artifacts[:1])
    tables = {
        "nights": _collect(channels, "nights", study, artifacts),
        "spectral": _collect(channels, "spectral", study, artifacts),
        "hypnograms": hypnograms.drop(columns=["channel", "artifacts"], errors="ignore"),
    }
    spectra = []
    for mode in artifacts:
        for channel in channels:
            folder = channel_dir(channel, study, mode) / "spectra"
            for path in sorted(folder.glob("*.csv")):
                spectra.append(
                    read_table(path).assign(record=path.stem, channel=channel, artifacts=mode)
                )
    tables["spectra"] = pd.concat(spectra, ignore_index=True) if spectra else pd.DataFrame()
    rejected = _collect(channels, "rejected", study, [m for m in artifacts if m == "rejected"])
    tables["rejected"] = rejected.drop(columns="artifacts", errors="ignore")
    tables = {
        name: meta.merge(frame, on="record") for name, frame in tables.items() if not frame.empty
    }
    for name, frame in tables.items():
        write_table(frame, sleep_edf_dir(study) / f"{name}.csv")
    return tables


def collect_temazepam(
    channels: Sequence[str] = CHANNELS,
    records: pd.DataFrame | None = None,
    artifacts: Sequence[str] = ARTIFACT_MODES,
) -> dict[str, pd.DataFrame]:
    """Join the cached telemetry nights with the subject table and write them."""
    records = records if records is not None else sleep_edf.list_records()
    return collect_nights(channels, records, "telemetry", artifacts)


def load_temazepam(names: Sequence[str] = ("nights", "spectral", "hypnograms", "spectra")):
    return {name: read_table(sleep_edf_dir() / f"{name}.csv") for name in names}


def temazepam_multiverse(
    nights: pd.DataFrame,
    records: pd.DataFrame | None = None,
    value: str = "density",
    dimensions: Sequence[str] = MULTIVERSE_DIMENSIONS,
    **options,
) -> pd.DataFrame:
    """The paired drug effect for every variant, channel, stage set, artifact choice and subject set."""
    records = records if records is not None else sleep_edf.list_records()
    dimensions = [d for d in dimensions if d in nights.columns]
    results = run_multiverse(nights, dimensions, value, subject_sets(records), **options)
    write_table(results, sleep_edf_dir() / f"multiverse_{value}.csv")
    return results
