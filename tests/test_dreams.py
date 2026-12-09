import numpy as np
import pytest

from spindlebench.datasets import dreams
from spindlebench.staging import N2, N3, UNKNOWN, WAKE

HYPNOGRAM_CODES = [5] * 10 + [2] * 300 + [0] * 40 + [-2] * 10


def write_excerpt(folder, number=3, extra_samples=7, second_expert=True):
    sf = dreams.SAMPLING_RATES[number]
    n = int(dreams.EXCERPT_DURATION * sf) + extra_samples
    signal = np.random.default_rng(number).normal(0.0, 20.0, n)
    body = "\r\n".join(f"{value:10.4f}" for value in signal)
    (folder / f"excerpt{number}.txt").write_text(f"[C3-A1]\r\n{body}\r\n", encoding="latin-1")
    (folder / f"Visual_scoring1_excerpt{number}.txt").write_text(
        "[vis1_Spindles/C3-A1]\r\n  10.5000\t    0.8000\r\n 200.2500\t    1.2000\r\n"
    )
    if second_expert:
        (folder / f"Visual_scoring2_excerpt{number}.txt").write_text(
            "[vis2_Spindles/C3-A1]\r\n  11.0000\t    1.0000\r\n"
        )
    (folder / f"Hypnogram_excerpt{number}.txt").write_text(
        "[Hypnogram]\r\n" + "\r\n".join(str(code) for code in HYPNOGRAM_CODES) + "\r\n"
    )
    return signal


def test_read_scoring_parses_start_and_duration(tmp_path):
    write_excerpt(tmp_path)
    events = dreams.read_scoring(tmp_path / "Visual_scoring1_excerpt3.txt")
    assert events["start"].tolist() == [10.5, 200.25]
    assert events["end"].tolist() == pytest.approx([11.3, 201.45])
    assert events["duration"].tolist() == pytest.approx([0.8, 1.2])


def test_read_hypnogram_maps_rk_codes_to_aasm(tmp_path):
    write_excerpt(tmp_path)
    hypnogram = dreams.read_hypnogram(tmp_path / "Hypnogram_excerpt3.txt")
    assert hypnogram.epoch_length == dreams.HYPNOGRAM_EPOCH
    assert hypnogram.n_epochs == 360
    assert hypnogram.duration == dreams.EXCERPT_DURATION
    assert hypnogram.stages[0] == WAKE
    assert hypnogram.stages[10] == N2
    assert hypnogram.stages[310] == N3
    assert hypnogram.stages[-1] == UNKNOWN


def test_read_signal_returns_values_and_channel(tmp_path):
    signal = write_excerpt(tmp_path)
    values, channel = dreams.read_signal(tmp_path / "excerpt3.txt")
    assert channel == "C3-A1"
    np.testing.assert_allclose(values, signal, atol=1e-4)


def test_load_excerpt_trims_to_nominal_length_and_resamples(tmp_path):
    write_excerpt(tmp_path)
    recording = dreams.load_excerpt(3, root=tmp_path)
    assert recording.sf == 100.0
    assert recording.n_samples == 180_000
    assert recording.meta["original_sf"] == 50.0
    assert recording.meta["trimmed_samples"] == 7
    assert set(recording.annotations) == {"expert1", "expert2"}
    assert recording.stage_minutes(N2) == pytest.approx(25.0)


def test_load_excerpt_can_keep_the_native_rate(tmp_path):
    signal = write_excerpt(tmp_path)
    recording = dreams.load_excerpt(3, root=tmp_path, target_sf=None)
    assert recording.sf == 50.0
    np.testing.assert_allclose(recording.signal, signal[:90_000], atol=1e-4)


def test_load_excerpt_without_second_scorer(tmp_path):
    write_excerpt(tmp_path, number=7, extra_samples=0, second_expert=False)
    recording = dreams.load_excerpt(7, root=tmp_path)
    assert set(recording.annotations) == {"expert1"}
    assert "expert2" not in recording.meta["scored_windows"]


def test_load_excerpt_rejects_unknown_numbers(tmp_path):
    with pytest.raises(ValueError):
        dreams.load_excerpt(9, root=tmp_path)


def test_scored_windows_reflect_partial_scoring_of_expert_one():
    assert dreams.scored_windows(1)["expert1"] == (0.0, dreams.EXPERT1_SCORED_UNTIL)
    assert dreams.scored_windows(1)["expert2"] == (0.0, dreams.EXCERPT_DURATION)
    assert "expert2" not in dreams.scored_windows(8)


requires_dreams = pytest.mark.skipif(
    not (dreams.default_root() / "excerpt1.txt").exists(), reason="DREAMS data not downloaded"
)


@pytest.mark.data
@requires_dreams
def test_real_database_matches_published_counts():
    recordings = dreams.load_all()
    expert1 = [len(r.annotations["expert1"]) for r in recordings]
    expert2 = [len(r.annotations["expert2"]) for r in recordings if "expert2" in r.annotations]
    assert expert1 == [52, 60, 5, 44, 56, 72, 18, 48]
    assert expert2 == [115, 52, 44, 25, 86, 87]
    assert all(r.n_samples == 180_000 and r.sf == 100.0 for r in recordings)
    assert all(
        r.annotations["expert1"]["end"].max() < dreams.EXPERT1_SCORED_UNTIL for r in recordings
    )
    assert [r.channel for r in recordings][:3] == ["C3-A1", "CZ-A1", "C3-A1"]
