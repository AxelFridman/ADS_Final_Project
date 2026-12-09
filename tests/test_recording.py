import numpy as np
import pytest

from spindlebench.events import make_events
from spindlebench.recording import Recording
from spindlebench.staging import Hypnogram


@pytest.fixture
def recording():
    sf = 10.0
    hypnogram = Hypnogram(np.array(["W", "N2", "N2", "N3"], dtype=object), epoch_length=30.0)
    return Recording(
        id="r1",
        signal=np.arange(1200, dtype=float),
        sf=sf,
        channel="C3-A1",
        hypnogram=hypnogram,
        annotations={"expert1": make_events([35.0, 58.0, 100.0], [36.0, 62.0, 101.0])},
    )


def test_basic_properties(recording):
    assert recording.n_samples == 1200
    assert recording.duration == 120.0
    assert recording.times[-1] == pytest.approx(119.9)


def test_stage_mask_and_minutes(recording):
    assert recording.stage_mask(["N2"]).sum() == 600
    assert recording.stage_mask(None).all()
    assert recording.stage_minutes(["N2", "N3"]) == pytest.approx(1.5)


def test_missing_hypnogram_selects_everything():
    rec = Recording("r", np.zeros(50), 10.0, "Cz")
    assert rec.stage_mask(["N2"]).all()
    assert rec.stage_minutes(["N2"]) == pytest.approx(5.0 / 60.0)


def test_invalid_sampling_rate():
    with pytest.raises(ValueError):
        Recording("r", np.zeros(5), 0.0, "Cz")


def test_segment_rebases_signal_annotations_and_hypnogram(recording):
    part = recording.segment(30.0, 60.0)
    assert part.n_samples == 300
    assert part.signal[0] == 300.0
    events = part.annotations["expert1"]
    assert events["start"].tolist() == pytest.approx([5.0, 28.0])
    assert events["end"].tolist() == pytest.approx([6.0, 30.0])
    assert part.hypnogram.stages.tolist() == ["N2"]
    assert part.meta["segment"] == (30.0, 60.0)
    assert recording.n_samples == 1200
