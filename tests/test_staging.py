import numpy as np
import pytest

from spindlebench.staging import NREM, Hypnogram


@pytest.fixture
def hypnogram():
    return Hypnogram.from_rk(["W", "1", "2", "3", "4", "R", "M", "?"], epoch_length=30.0)


def test_rk_codes_map_to_aasm(hypnogram):
    assert hypnogram.stages.tolist() == ["W", "N1", "N2", "N3", "N3", "R", "MT", "UNK"]
    assert hypnogram.duration == 240.0


def test_invalid_labels_and_epoch_length_are_rejected():
    with pytest.raises(ValueError):
        Hypnogram(np.array(["N5"]), 30.0)
    with pytest.raises(ValueError):
        Hypnogram(np.array(["W"]), 0.0)


def test_minutes_and_summary(hypnogram):
    assert hypnogram.minutes(NREM) == pytest.approx(1.5)
    assert hypnogram.minutes("N2") == pytest.approx(0.5)
    summary = hypnogram.summary()
    assert summary["N3"] == pytest.approx(1.0)
    assert summary.sum() == pytest.approx(4.0)
    with pytest.raises(ValueError):
        hypnogram.minutes("N4")


def test_per_sample_labels_respect_onset():
    hyp = Hypnogram(np.array(["N2", "N3"], dtype=object), epoch_length=2.0, onset=1.0)
    labels = hyp.per_sample(n_samples=12, sf=2.0)
    assert labels.tolist() == ["UNK", "UNK"] + ["N2"] * 4 + ["N3"] * 4 + ["UNK", "UNK"]


def test_stage_mask_and_yasa_codes(hypnogram):
    sf = 1.0
    mask = hypnogram.stage_mask(NREM, 240, sf)
    assert mask.sum() == 90
    codes = hypnogram.to_yasa(240, sf)
    assert codes[0] == 0 and codes[60] == 2 and codes[100] == 3 and codes[150] == 4
    assert codes[190] == -1 and codes[230] == -2


def test_crop_keeps_whole_epochs_and_rebases_onset(hypnogram):
    cropped = hypnogram.crop(45.0, 150.0)
    assert cropped.stages.tolist() == ["N2", "N3", "N3"]
    assert cropped.onset == pytest.approx(15.0)
    assert hypnogram.crop(500.0, 600.0).n_epochs == 0
