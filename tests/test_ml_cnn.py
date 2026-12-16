import numpy as np
import pandas as pd
import pytest

from spindlebench.ml import cnn
from spindlebench.recording import Recording

torch = pytest.importorskip("torch", reason="the 1D CNN needs the optional dl extra")

SF = 100.0


def make_recording(name: str, seed: int) -> Recording:
    rng = np.random.default_rng(seed)
    signal = rng.standard_normal(round(60 * SF)) * 20.0
    return Recording(id=name, channel="EEG", signal=signal, sf=SF)


def make_frame(name: str, n: int) -> pd.DataFrame:
    starts = np.arange(n) * 3.0 + 1.0
    return pd.DataFrame(
        {
            "recording": name,
            "start": starts,
            "end": starts + 1.0,
            "label": np.tile([0, 1], n)[:n],
        }
    )


def test_candidate_windows_have_two_channels_of_the_requested_length():
    recording = make_recording("a", 0)
    frame = make_frame("a", 5)
    windows = cnn.candidate_windows(frame, recording, window=2.0)
    assert windows.shape == (5, 2, round(2.0 * SF))
    assert np.isfinite(windows).all()


def test_stack_windows_keeps_the_table_row_order():
    recordings = [make_recording("a", 0), make_recording("b", 1)]
    frame = pd.concat([make_frame("a", 3), make_frame("b", 2)], ignore_index=True)
    stacked = cnn.stack_windows(frame, recordings)
    assert stacked.shape[0] == len(frame)
    first = cnn.candidate_windows(frame[frame.recording == "a"], recordings[0])
    assert np.allclose(stacked[:3], first)


def test_the_net_returns_one_logit_per_window():
    net = cnn.make_net(200).eval()
    with torch.no_grad():
        out = net(torch.zeros(4, 2, 200))
    assert out.shape == (4, 1)


def test_augmentation_keeps_the_batch_shape_and_changes_it():
    batch = torch.randn(8, 2, 200)
    generator = torch.Generator().manual_seed(0)
    changed = cnn.augment(batch, generator)
    assert changed.shape == batch.shape
    assert not torch.allclose(changed, batch)


def test_cross_validate_predicts_every_candidate_without_its_own_recording():
    recordings = [make_recording(name, seed) for seed, name in enumerate("abc")]
    frame = pd.concat([make_frame(name, 6) for name in "abc"], ignore_index=True)
    windows = cnn.stack_windows(frame, recordings)
    result = cnn.cross_validate(frame, windows, epochs=1, seed=0)
    assert np.isfinite(result.probability).all()
    assert 0.0 <= result.threshold <= 1.0


def test_pooled_scores_count_unproposed_gold_events_as_misses():
    probability = np.array([0.9, 0.1, 0.8])
    labels = np.array([1, 0, 1])
    scores = cnn.pooled_scores(probability, labels, 0.5, n_gold=5)
    assert scores["tp"] == 2
    assert scores["fp"] == 0
    assert scores["fn"] == 3
