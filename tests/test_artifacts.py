import numpy as np
import pytest

from spindlebench.artifacts import (
    MIN_EPOCHS,
    artifact_epochs,
    epoch_statistics,
    reject_artifacts,
)
from spindlebench.recording import Recording
from spindlebench.staging import N2, UNKNOWN, WAKE, Hypnogram

SF = 100.0
EPOCH = int(30 * SF)


def night(n_epochs=60, n_wake=0, seed=0):
    rng = np.random.default_rng(seed)
    scale = 20.0 * np.exp(0.3 * rng.standard_normal(n_epochs))
    signal = (rng.standard_normal((n_epochs, EPOCH)) * scale[:, None]).ravel()
    stages = np.array([WAKE] * n_wake + [N2] * (n_epochs - n_wake), dtype=object)
    return Recording("night", signal, SF, "EEG Fpz-Cz", Hypnogram(stages, 30.0))


def epoch(k):
    return slice(k * EPOCH, (k + 1) * EPOCH)


def test_epoch_statistics_measure_every_epoch():
    recording = night(4)
    recording.signal[epoch(2)] = 0.0
    recording.signal[100] = 900.0
    stats = epoch_statistics(recording)
    assert stats["stage"].tolist() == [N2] * 4
    assert stats.loc[2, "sd"] == 0.0
    assert stats.loc[0, "peak"] == pytest.approx(900.0)


def test_epochs_past_the_end_of_the_signal_have_no_statistics():
    full = night(4)
    cut = Recording("cut", full.signal[: int(3.5 * EPOCH)], SF, full.channel, full.hypnogram)
    stats = epoch_statistics(cut)
    assert np.isnan(stats.loc[3, "sd"])
    assert not artifact_epochs(cut)[3]


def test_bursts_flat_lines_and_ceiling_hits_are_rejected():
    recording = night(60)
    recording.signal[epoch(5)] *= 30.0
    recording.signal[epoch(10)] *= 0.01
    recording.signal[epoch(20).start + 50] = 800.0
    assert np.flatnonzero(artifact_epochs(recording)).tolist() == [5, 10, 20]
    assert np.flatnonzero(artifact_epochs(recording, ceiling=np.inf)).tolist() == [5, 10]


def test_short_recordings_fall_back_to_the_ceiling():
    recording = night(MIN_EPOCHS - 1)
    recording.signal[epoch(2)] *= 0.01
    recording.signal[epoch(4).start] = 800.0
    assert np.flatnonzero(artifact_epochs(recording)).tolist() == [4]


def test_rejected_epochs_leave_the_stage_mask_and_the_minutes():
    recording = night(60, n_wake=10)
    recording.signal[epoch(3)] *= 30.0
    recording.signal[epoch(15)] *= 30.0
    clean = reject_artifacts(recording)
    assert clean.meta["rejected_epochs"] == {WAKE: 1, N2: 1}
    assert clean.hypnogram.stages[3] == UNKNOWN
    assert clean.hypnogram.stages[15] == UNKNOWN
    assert clean.stage_minutes(N2) == pytest.approx(recording.stage_minutes(N2) - 0.5)
    assert not clean.stage_mask(N2)[epoch(15)].any()
    assert recording.hypnogram.stages[15] == N2
    np.testing.assert_array_equal(clean.signal, recording.signal)


def test_artifact_rejection_needs_a_hypnogram():
    recording = Recording("bare", np.zeros(EPOCH), SF, "EEG")
    with pytest.raises(ValueError, match="hypnogram"):
        reject_artifacts(recording)
