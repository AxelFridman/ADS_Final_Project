import numpy as np
import pandas as pd
import pytest

from spindlebench.events import make_events
from spindlebench.vision.windows import candidate_windows, traces

SF = 100.0


def fake_traces(seconds=20.0):
    n = round(seconds * SF)
    return np.arange(2 * n, dtype=float).reshape(2, n)


def test_candidate_windows_shape_and_dtype():
    events = make_events([8.0, 12.0, 15.0], [9.0, 13.0, 16.0])
    out = candidate_windows(events, fake_traces(), SF)
    assert out.shape == (3, 3, 500)
    assert out.dtype == np.float32


def test_no_candidates_gives_empty_array():
    events = make_events([], [])
    out = candidate_windows(events, fake_traces(), SF)
    assert out.shape == (0, 3, 500)
    assert out.dtype == np.float32


def test_candidate_channel_marks_the_event_samples_and_is_centred():
    events = make_events([10.0], [11.0])
    flag = candidate_windows(events, fake_traces(), SF)[0, 2]
    on = np.flatnonzero(flag)
    assert set(np.unique(flag)) == {0.0, 1.0}
    assert on.size == 100
    assert np.array_equal(on, np.arange(on[0], on[0] + 100))
    assert (on[0] + on[-1]) / 2 == pytest.approx(500 / 2 - 0.5)
    first = round((10.5 - 2.5) * SF)
    assert (first + on[0]) / SF == pytest.approx(10.0)


def test_samples_before_the_recording_start_are_zero():
    events = make_events([0.5], [1.5])
    out = candidate_windows(events, np.ones((2, 2000)), SF)[0]
    assert np.all(out[:2, :150] == 0.0)
    assert np.all(out[:2, 150:] == 1.0)
    assert out[2, :150].sum() == 0.0
    assert out[2].sum() == 100.0


def test_samples_after_the_recording_end_are_zero():
    events = make_events([18.5], [19.5])
    out = candidate_windows(events, np.ones((2, 2000)), SF)[0]
    assert np.all(out[:2, :350] == 1.0)
    assert np.all(out[:2, 350:] == 0.0)


def test_trace_channels_match_the_input_slices():
    recording = fake_traces()
    events = make_events([10.0], [11.0])
    out = candidate_windows(events, recording, SF)[0]
    assert np.array_equal(out[0], recording[0, 800:1300])
    assert np.array_equal(out[1], recording[1, 800:1300])


def test_window_length_sets_the_sample_count():
    events = pd.DataFrame({"start": [10.0], "end": [11.0]})
    assert candidate_windows(events, fake_traces(), SF, length=3.0).shape == (1, 3, 300)
    assert candidate_windows(events, fake_traces(), SF, length=10.0).shape == (1, 3, 1000)


def test_traces_shape_and_sigma_selectivity():
    t = np.arange(round(60 * SF)) / SF
    inside = traces(np.sin(2 * np.pi * 13.0 * t), SF)
    outside = traces(np.sin(2 * np.pi * 2.0 * t), SF)
    assert inside.shape == (2, t.size)
    middle = slice(1000, -1000)
    assert np.abs(inside[1, middle]).max() > 0.7
    assert np.abs(outside[1, middle]).max() < 0.1
