import numpy as np
import pandas as pd
import pytest

from spindlebench.dsp import bandpass
from spindlebench.events import make_events
from spindlebench.features import (
    CONTEXT_BANDS,
    background_ratio,
    centred_windows,
    characterize,
    context_powers,
    envelope_peak,
)

SF = 100.0


def burst(seconds=20.0, onset=8.0, duration=1.5, frequency=13.0, amplitude=40.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    x = noise * rng.standard_normal(round(seconds * SF))
    n = round(duration * SF)
    t = np.arange(n) / SF
    i = round(onset * SF)
    x[i : i + n] += amplitude * np.hanning(n) * np.sin(2 * np.pi * frequency * t)
    return x, make_events([onset], [onset + duration])


@pytest.mark.parametrize("frequency", [11.5, 13.0, 14.5])
def test_characterize_recovers_frequency_and_oscillation_count(frequency):
    x, events = burst(frequency=frequency)
    row = characterize(events, x, SF).iloc[0]
    assert row["frequency"] == pytest.approx(frequency, abs=0.4)
    assert row["oscillations"] == pytest.approx(frequency * 1.5, abs=2)


def test_characterize_amplitude_and_symmetry_of_a_hann_burst():
    x, events = burst(amplitude=40.0)
    row = characterize(events, x, SF).iloc[0]
    assert row["amplitude"] == pytest.approx(80.0, rel=0.1)
    assert row["raw_amplitude"] == pytest.approx(80.0, rel=0.05)
    assert row["sigma_rms"] == pytest.approx(40.0 * np.sqrt(3 / 8) / np.sqrt(2), rel=0.1)
    assert row["symmetry"] == pytest.approx(0.5, abs=0.05)


def test_characterize_symmetry_follows_the_envelope_peak():
    n = round(1.5 * SF)
    t = np.arange(n) / SF
    ramp = np.linspace(0.0, 1.0, n) ** 3
    x = np.zeros(round(20 * SF))
    x[800 : 800 + n] = 40.0 * ramp * np.sin(2 * np.pi * 13.0 * t)
    row = characterize(make_events([8.0], [9.5]), x, SF).iloc[0]
    assert row["symmetry"] > 0.85


def test_characterize_leaves_too_short_events_undefined():
    x, _ = burst()
    out = characterize(make_events([1.0, 5.0], [1.01, 5.0]), x, SF)
    assert out.isna().all().all()


def test_centred_windows_centre_on_events_and_reflect_at_the_edges():
    x = np.arange(1000.0)
    events = make_events([0.0, 4.5, 9.9], [0.2, 5.5, 10.0])
    windows = centred_windows(events, x, SF, 2.0)
    assert windows.shape == (3, 200)
    assert windows[0, 100] == 10.0
    assert windows[0, 0] == 90.0
    assert windows[1, 100] == 500.0
    assert windows[1, 0] == 400.0
    assert windows[2, 100] == 995.0
    assert windows.min() >= 0.0
    assert windows.max() <= 999.0
    assert centred_windows(make_events([], []), x, SF, 2.0).shape == (0, 200)


@pytest.mark.parametrize(
    ("band", "frequency"),
    [("delta", 2.0), ("theta", 6.0), ("alpha", 9.5), ("sigma", 13.0), ("beta", 22.0)],
)
def test_context_powers_find_the_band_of_a_pure_tone(band, frequency):
    t = np.arange(round(30 * SF)) / SF
    events = make_events([14.0], [16.0])
    row = context_powers(events, np.sin(2 * np.pi * frequency * t), SF).iloc[0]
    assert row[f"rel_{band}"] > 0.9
    assert row[[f"rel_{b}" for b in CONTEXT_BANDS]].sum() <= 1.0 + 1e-9


def test_log_power_scales_with_amplitude_squared():
    x = np.random.default_rng(1).standard_normal(round(30 * SF))
    events = make_events([10.0], [11.0])
    small = context_powers(events, x, SF)["log_power"].iloc[0]
    large = context_powers(events, 10.0 * x, SF)["log_power"].iloc[0]
    assert large - small == pytest.approx(2.0)


def test_background_ratio_separates_bursts_from_background():
    x, spindle = burst(seconds=30.0, onset=14.0, noise=5.0)
    sigma = bandpass(x, SF, 11.0, 16.0)
    events = pd.concat([spindle, make_events([4.0], [5.5])], ignore_index=True)
    ratio = background_ratio(events, sigma, SF)
    assert ratio[0] > 3.0
    assert 0.5 < ratio[1] < 2.0


def test_envelope_peak_matches_burst_amplitude():
    x, events = burst(amplitude=40.0)
    sigma = bandpass(x, SF, 11.0, 16.0)
    assert envelope_peak(events, sigma, SF)[0] == pytest.approx(40.0, rel=0.1)
