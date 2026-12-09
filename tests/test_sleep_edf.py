import datetime as dt

import numpy as np
import pytest

from spindlebench.datasets import sleep_edf
from spindlebench.staging import N1, N2, N3, REM, UNKNOWN, WAKE

UTC = dt.timezone.utc


def test_parse_record_name_reads_subject_and_night():
    assert sleep_edf.parse_record_name("ST7011J0-PSG.edf") == (1, 1)
    assert sleep_edf.parse_record_name("ST7242JO-Hypnogram.edf") == (24, 2)
    with pytest.raises(ValueError):
        sleep_edf.parse_record_name("SC4001E0-PSG.edf")


def test_parse_cassette_name_reads_subject_and_night():
    assert sleep_edf.parse_cassette_name("SC4001E0-PSG.edf") == (0, 1)
    assert sleep_edf.parse_cassette_name("SC4822EC-Hypnogram.edf") == (82, 2)
    with pytest.raises(ValueError):
        sleep_edf.parse_cassette_name("ST7011J0-PSG.edf")


def test_study_of_tells_telemetry_from_cassette_records():
    assert sleep_edf.study_of("ST7011") == "telemetry"
    assert sleep_edf.study_of("SC4012") == "cassette"
    with pytest.raises(ValueError):
        sleep_edf.study_of("excerpt1")


def test_last_sleep_end_ignores_trailing_wake():
    hypnogram = sleep_edf.hypnogram_from_annotations(
        [0.0, 60.0, 120.0, 180.0],
        [60.0, 60.0, 60.0, 600.0],
        ["Sleep stage W", "Sleep stage 2", "Sleep stage R", "Sleep stage W"],
    )
    assert sleep_edf.last_sleep_end(hypnogram) == 180.0
    awake = sleep_edf.hypnogram_from_annotations([30.0], [90.0], ["Sleep stage W"])
    assert sleep_edf.last_sleep_end(awake) == 30.0


def test_hypnogram_expands_runs_into_thirty_second_epochs():
    hypnogram = sleep_edf.hypnogram_from_annotations(
        [0.0, 60.0, 150.0, 180.0],
        [60.0, 90.0, 30.0, 60.0],
        ["Sleep stage W", "Sleep stage 2", "Sleep stage 4", "Sleep stage R"],
    )
    assert hypnogram.epoch_length == 30.0
    assert hypnogram.onset == 0.0
    assert hypnogram.stages.tolist() == [WAKE, WAKE, N2, N2, N2, N3, REM, REM]


def test_hypnogram_gaps_and_unscored_runs_become_unknown():
    hypnogram = sleep_edf.hypnogram_from_annotations(
        [30.0, 120.0, 150.0],
        [30.0, 30.0, 30.0],
        ["Sleep stage 1", "Sleep stage ?", "Sleep stage 2"],
    )
    assert hypnogram.onset == 30.0
    assert hypnogram.stages.tolist() == [N1, UNKNOWN, UNKNOWN, UNKNOWN, N2]


def test_hypnogram_ignores_non_stage_annotations():
    hypnogram = sleep_edf.hypnogram_from_annotations(
        [0.0, 10.0, 30.0], [30.0, 0.0, 30.0], ["Sleep stage W", "Lights off", "Movement time"]
    )
    assert hypnogram.stages.tolist() == [WAKE, "MT"]


def test_hypnogram_without_stage_annotations_is_empty():
    hypnogram = sleep_edf.hypnogram_from_annotations([0.0], [0.0], ["Lights off"])
    assert hypnogram.n_epochs == 0


@pytest.mark.parametrize(
    ("start", "clock", "expected"),
    [
        (dt.datetime(1994, 7, 12, 23, 0, tzinfo=UTC), dt.time(23, 1), 60.0),
        (dt.datetime(1994, 7, 12, 23, 50, tzinfo=UTC), dt.time(0, 10), 1200.0),
        (dt.datetime(1994, 9, 19, 0, 0, 30, tzinfo=UTC), dt.time(0, 0), 0.0),
        (dt.datetime(1994, 7, 27, 22, 31, 30, tzinfo=UTC), dt.time(22, 37), 330.0),
        (dt.datetime(1994, 7, 28, 0, 5, tzinfo=UTC), dt.time(23, 55), 0.0),
    ],
)
def test_seconds_until_handles_midnight(start, clock, expected):
    assert sleep_edf.seconds_until(start, clock) == expected


requires_sleep_edf = pytest.mark.skipif(
    not (sleep_edf.default_root() / "ST-subjects.xls").exists(),
    reason="Sleep-EDF telemetry not downloaded",
)


@pytest.mark.data
@requires_sleep_edf
def test_subject_table_has_one_night_per_condition():
    subjects = sleep_edf.load_subjects()
    assert len(subjects) == 22
    assert (subjects["placebo_night"] != subjects["temazepam_night"]).all()
    assert set(subjects["sex"]) == {"F", "M"}


@pytest.mark.data
@requires_sleep_edf
def test_records_pair_every_subject_with_both_conditions():
    records = sleep_edf.list_records()
    assert len(records) == 44
    conditions = records.groupby("subject")["condition"].apply(lambda values: sorted(values))
    assert all(value == ["placebo", "temazepam"] for value in conditions)


@pytest.mark.data
@requires_sleep_edf
def test_load_night_crops_to_lights_off_and_returns_microvolts():
    recording = sleep_edf.load_night("ST7011")
    assert recording.sf == 100.0
    assert recording.meta["condition"] == "placebo"
    assert recording.meta["lights_off_offset"] == 60.0
    assert 5.0 < float(np.std(recording.signal)) < 500.0
    assert recording.hypnogram.duration <= recording.duration + 1e-6
    assert recording.stage_minutes(N2) > 60.0
    assert sleep_edf.unknown_fraction(recording) < 0.05


requires_cassette = pytest.mark.skipif(
    not (sleep_edf.default_root() / "SC-subjects.xls").exists(),
    reason="Sleep-EDF cassette not downloaded",
)


@pytest.mark.data
@requires_cassette
def test_cassette_subjects_hold_adults_of_both_sexes():
    nights = sleep_edf.load_cassette_subjects()
    assert len(nights) == 153
    assert nights["subject"].nunique() == 78
    assert nights["age"].between(25, 101).all()
    assert set(nights["sex"]) == {"F", "M"}


@pytest.mark.data
@requires_cassette
def test_cassette_records_are_drug_free_nights_with_telemetry_columns():
    records = sleep_edf.list_cassette_records()
    assert len(records) == 153
    assert set(records["condition"]) == {"baseline"}
    assert set(records["night"]) == {1, 2}
    assert list(records.columns) == list(sleep_edf.list_records().columns)


@pytest.mark.data
@requires_cassette
def test_load_cassette_night_keeps_the_sleep_period():
    recording = sleep_edf.load_night("SC4001")
    hypnogram = recording.hypnogram
    assert recording.sf == 100.0
    assert recording.meta["database"] == "Sleep-EDF cassette"
    assert recording.meta["lights_off_offset"] > 0
    assert recording.duration < 14 * 3600
    assert recording.stage_minutes(N2) > 60.0
    trailing = recording.duration - (sleep_edf.last_sleep_end(hypnogram) - hypnogram.onset)
    assert trailing <= sleep_edf.WAKE_MARGIN + hypnogram.epoch_length
