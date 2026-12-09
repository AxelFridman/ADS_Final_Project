"""Loaders for Sleep-EDF Expanded (Kemp et al., 2000).

The telemetry study pairs a placebo and a temazepam night per subject; the cassette study
holds up to two drug-free home nights of healthy adults aged 25-101.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from spindlebench import paths
from spindlebench.recording import Recording
from spindlebench.staging import N1, N2, N3, REM, UNKNOWN, Hypnogram

CHANNELS = ("EEG Fpz-Cz", "EEG Pz-Oz")
CONDITIONS = ("placebo", "temazepam")
EPOCH_LENGTH = 30.0
RECORD_PATTERN = re.compile(r"^ST7(\d{2})(\d)")
CASSETTE_PATTERN = re.compile(r"^SC4(\d{2})(\d)")
ASLEEP = (N1, N2, N3, REM)
WAKE_MARGIN = 1800.0
ANNOTATION_TO_RK = {
    "Sleep stage W": "W",
    "Sleep stage 1": "1",
    "Sleep stage 2": "2",
    "Sleep stage 3": "3",
    "Sleep stage 4": "4",
    "Sleep stage R": "R",
    "Sleep stage ?": "?",
    "Movement time": "M",
}


def default_root() -> Path:
    return paths.sleep_edf_dir()


def telemetry_dir(root: Path | None = None) -> Path:
    return (Path(root) if root is not None else default_root()) / "sleep-telemetry"


def cassette_dir(root: Path | None = None) -> Path:
    return (Path(root) if root is not None else default_root()) / "sleep-cassette"


def _excel_time(value: float, datemode: int) -> dt.time:
    import xlrd

    hour, minute, second = xlrd.xldate_as_tuple(value, datemode)[3:]
    return dt.time(hour, minute, second)


def load_subjects(root: Path | None = None) -> pd.DataFrame:
    """Subject table from ST-subjects.xls: age, sex and which night was placebo or temazepam."""
    import xlrd

    path = (Path(root) if root is not None else default_root()) / "ST-subjects.xls"
    book = xlrd.open_workbook(path)
    sheet = book.sheet_by_index(0)
    rows = []
    for index in range(sheet.nrows):
        cells = sheet.row_values(index)
        if not isinstance(cells[0], float):
            continue
        rows.append(
            {
                "subject": int(cells[0]),
                "age": int(cells[1]),
                "sex": "M" if int(cells[2]) == 1 else "F",
                "placebo_night": int(cells[3]),
                "placebo_lights_off": _excel_time(cells[4], book.datemode),
                "temazepam_night": int(cells[5]),
                "temazepam_lights_off": _excel_time(cells[6], book.datemode),
            }
        )
    return pd.DataFrame(rows).sort_values("subject").reset_index(drop=True)


def load_cassette_subjects(root: Path | None = None) -> pd.DataFrame:
    """Night table from SC-subjects.xls: age, sex (coded F=1, M=2 there) and lights-off time."""
    import xlrd

    path = (Path(root) if root is not None else default_root()) / "SC-subjects.xls"
    book = xlrd.open_workbook(path)
    sheet = book.sheet_by_index(0)
    rows = []
    for index in range(sheet.nrows):
        cells = sheet.row_values(index)
        if not isinstance(cells[0], float):
            continue
        rows.append(
            {
                "subject": int(cells[0]),
                "night": int(cells[1]),
                "age": int(cells[2]),
                "sex": "F" if int(cells[3]) == 1 else "M",
                "lights_off": _excel_time(cells[4], book.datemode),
            }
        )
    return pd.DataFrame(rows).sort_values(["subject", "night"]).reset_index(drop=True)


def parse_record_name(name: str) -> tuple[int, int]:
    """Subject number and night number encoded in a telemetry file name (ST7ssN...)."""
    match = RECORD_PATTERN.match(Path(name).name)
    if match is None:
        raise ValueError(f"not a telemetry record name: {name}")
    return int(match.group(1)), int(match.group(2))


def parse_cassette_name(name: str) -> tuple[int, int]:
    """Subject number and night number encoded in a cassette file name (SC4ssN...)."""
    match = CASSETTE_PATTERN.match(Path(name).name)
    if match is None:
        raise ValueError(f"not a cassette record name: {name}")
    return int(match.group(1)), int(match.group(2))


def study_of(record: str) -> str:
    """'cassette' for SC4... records, 'telemetry' for ST7... records."""
    name = Path(str(record)).name
    if CASSETTE_PATTERN.match(name):
        return "cassette"
    if RECORD_PATTERN.match(name):
        return "telemetry"
    raise ValueError(f"not a Sleep-EDF record name: {record}")


def list_records(root: Path | None = None) -> pd.DataFrame:
    """One row per night with condition, lights-off time and the PSG/hypnogram paths."""
    folder = telemetry_dir(root)
    subjects = load_subjects(root).set_index("subject")
    rows = []
    for psg in sorted(folder.glob("ST7*-PSG.edf")):
        subject, night = parse_record_name(psg.name)
        hypnograms = sorted(folder.glob(f"{psg.name[:6]}*-Hypnogram.edf"))
        if not hypnograms or subject not in subjects.index:
            continue
        info = subjects.loc[subject]
        condition = "placebo" if night == info["placebo_night"] else "temazepam"
        rows.append(
            {
                "record": psg.name[:6],
                "subject": subject,
                "night": night,
                "condition": condition,
                "age": int(info["age"]),
                "sex": info["sex"],
                "lights_off": info[f"{condition}_lights_off"],
                "psg_path": psg,
                "hypnogram_path": hypnograms[0],
            }
        )
    return pd.DataFrame(rows).sort_values(["subject", "condition"]).reset_index(drop=True)


def list_cassette_records(root: Path | None = None) -> pd.DataFrame:
    """One row per drug-free cassette night, with the columns of `list_records`."""
    folder = cassette_dir(root)
    nights = load_cassette_subjects(root).set_index(["subject", "night"])
    rows = []
    for psg in sorted(folder.glob("SC4*-PSG.edf")):
        subject, night = parse_cassette_name(psg.name)
        hypnograms = sorted(folder.glob(f"{psg.name[:6]}*-Hypnogram.edf"))
        if not hypnograms or (subject, night) not in nights.index:
            continue
        info = nights.loc[(subject, night)]
        rows.append(
            {
                "record": psg.name[:6],
                "subject": subject,
                "night": night,
                "condition": "baseline",
                "age": int(info["age"]),
                "sex": info["sex"],
                "lights_off": info["lights_off"],
                "psg_path": psg,
                "hypnogram_path": hypnograms[0],
            }
        )
    return pd.DataFrame(rows).sort_values(["subject", "night"]).reset_index(drop=True)


def hypnogram_from_annotations(
    onsets: Sequence[float], durations: Sequence[float], descriptions: Iterable[str]
) -> Hypnogram:
    """Expand EDF+ stage annotations into 30 s epochs; gaps become UNK."""
    onsets = np.asarray(onsets, dtype=float)
    durations = np.asarray(durations, dtype=float)
    descriptions = [str(text) for text in descriptions]
    keep = [i for i, text in enumerate(descriptions) if text in ANNOTATION_TO_RK]
    if not keep:
        return Hypnogram(np.array([], dtype=object), EPOCH_LENGTH)
    first = onsets[keep[0]]
    end = max(onsets[i] + durations[i] for i in keep)
    n_epochs = round((end - first) / EPOCH_LENGTH)
    labels = np.full(n_epochs, "?", dtype=object)
    for i in keep:
        start = round((onsets[i] - first) / EPOCH_LENGTH)
        stop = start + round(durations[i] / EPOCH_LENGTH)
        labels[start:stop] = ANNOTATION_TO_RK[descriptions[i]]
    return Hypnogram.from_rk(labels, EPOCH_LENGTH, onset=float(first))


def read_hypnogram(path: Path) -> Hypnogram:
    import mne

    annotations = mne.read_annotations(path)
    return hypnogram_from_annotations(
        annotations.onset, annotations.duration, annotations.description
    )


def last_sleep_end(hypnogram: Hypnogram) -> float:
    """Seconds from the recording start to the end of the last epoch scored as sleep."""
    asleep = np.flatnonzero(np.isin(hypnogram.stages, ASLEEP))
    if asleep.size == 0:
        return hypnogram.onset
    return hypnogram.onset + (asleep[-1] + 1) * hypnogram.epoch_length


def seconds_until(start: dt.datetime, clock: dt.time) -> float:
    """Seconds from `start` to the next occurrence of wall-clock time `clock` (within 24 h)."""
    target = dt.datetime.combine(start.date(), clock, tzinfo=start.tzinfo)
    delta = (target - start).total_seconds()
    if delta < -12 * 3600:
        delta += 24 * 3600
    elif delta > 12 * 3600:
        delta -= 24 * 3600
    return max(delta, 0.0)


def load_night(
    record: str | pd.Series,
    channel: str = "EEG Fpz-Cz",
    root: Path | None = None,
    crop_to_lights_off: bool = True,
) -> Recording:
    """Load one night as a single-channel recording in microvolts.

    Telemetry nights end with their hypnogram. Cassette recordings run for about a day, so
    they also stop 30 min after the last epoch scored as sleep.
    """
    import mne

    if channel not in CHANNELS:
        raise ValueError(f"channel must be one of {CHANNELS}")
    study = study_of(record if isinstance(record, str) else record["record"])
    if isinstance(record, str):
        table = list_cassette_records(root) if study == "cassette" else list_records(root)
        matches = table[table["record"] == record]
        if matches.empty:
            raise KeyError(f"unknown record {record}")
        record = matches.iloc[0]
    raw = mne.io.read_raw_edf(record["psg_path"], include=[channel], preload=True, verbose="error")
    sf = float(raw.info["sfreq"])
    signal = raw.get_data(picks=[channel])[0] * 1e6
    hypnogram = read_hypnogram(record["hypnogram_path"])
    start = raw.info["meas_date"]
    tmin = seconds_until(start, record["lights_off"]) if crop_to_lights_off else 0.0
    tmax = min(signal.size / sf, hypnogram.onset + hypnogram.duration)
    if study == "cassette":
        tmax = min(tmax, last_sleep_end(hypnogram) + WAKE_MARGIN)
    recording = Recording(
        id=f"{record['record']}-{channel.split()[-1]}",
        signal=signal,
        sf=sf,
        channel=channel,
        hypnogram=hypnogram,
        meta={
            "database": f"Sleep-EDF {study}",
            "record": record["record"],
            "subject": int(record["subject"]),
            "night": int(record["night"]),
            "condition": record["condition"],
            "age": int(record["age"]),
            "sex": record["sex"],
            "recording_start": start,
            "lights_off_offset": tmin,
        },
    )
    if tmin > 0 or tmax < recording.duration:
        recording = recording.segment(tmin, tmax)
    return recording


def unknown_fraction(recording: Recording) -> float:
    if recording.hypnogram is None or recording.hypnogram.n_epochs == 0:
        return 1.0
    return float(np.mean(recording.hypnogram.stages == UNKNOWN))
