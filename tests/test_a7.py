import math

import numpy as np
import pandas as pd
import pytest

from spindlebench import paths
from spindlebench.detectors.a7 import (
    A7Detector,
    baseline_blocks,
    baseline_zscore,
    fill_forward,
    nearest_bin,
    windows_to_samples,
)


def literal_baseline_zscore(values, valid, n_baseline, percentiles=(10.0, 90.0)):
    available = np.flatnonzero(valid)
    n = min(n_baseline, available.size)
    low, high = np.nanpercentile(values[available], percentiles, method="hazen")
    half_up, half_down = math.ceil((n - 1) / 2), (n - 1) // 2
    out = np.empty(values.size)
    for window in range(values.size):
        later = np.flatnonzero(available >= window)
        position = later[0] + 1 if later.size else available.size
        if position <= half_up:
            block = available[:n]
        elif position >= available.size - half_down:
            block = available[available.size - n :]
        else:
            start = position - half_up
            block = available[start : start + n]
        kept = np.sort(values[block])
        kept = kept[(kept >= low) & (kept <= high)]
        mean = kept.mean() if kept.size else 0.0
        sd = kept.std(ddof=1) if kept.size > 1 else 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            out[window] = (values[window] - mean) / sd
    return out


def literal_windows_to_samples(values, step, length, n_samples):
    out = np.full(n_samples, np.nan)
    for sample in range(n_samples):
        covering = [
            values[i]
            for i in range(values.size)
            if i * step <= sample < i * step + length and not np.isnan(values[i])
        ]
        if covering:
            out[sample] = np.mean(covering)
    return fill_forward(out)


def test_nearest_bin_prefers_the_higher_bin_on_ties():
    freqs = np.arange(0.0, 50.5, 0.5)
    assert nearest_bin(freqs, 11.0) == 22
    assert nearest_bin(freqs, 11.25) == 23
    assert nearest_bin(freqs, 11.2) == 22
    assert nearest_bin(freqs, 80.0) == freqs.size - 1


def test_baseline_blocks_are_centred_and_shifted_inwards():
    available = np.arange(0, 40, 2)
    first, last = baseline_blocks(40, available, 7)
    assert (last - first == 7).all()
    assert first[0] == 0
    assert first[-1] == available.size - 7
    assert first[20] == 10 + 1 - 3


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_baseline_zscore_matches_the_literal_matlab_loop(seed):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=400).cumsum() * 0.1 + rng.normal(size=400)
    valid = rng.random(400) > 0.3
    valid[50:120] = False
    expected = literal_baseline_zscore(values, valid, 37)
    np.testing.assert_allclose(baseline_zscore(values, valid, 37), expected, rtol=1e-9, atol=1e-9)


def test_baseline_zscore_with_short_baseline_uses_all_valid_windows():
    values = np.arange(20.0)
    valid = np.zeros(20, dtype=bool)
    valid[[3, 7, 11, 15]] = True
    expected = literal_baseline_zscore(values, valid, 298)
    np.testing.assert_allclose(baseline_zscore(values, valid, 298), expected)


def test_baseline_zscore_without_valid_windows_is_nan():
    assert np.isnan(baseline_zscore(np.ones(5), np.zeros(5, dtype=bool), 3)).all()


def test_baseline_zscore_skips_undefined_windows_as_matlab_prctile_does():
    rng = np.random.default_rng(3)
    values = rng.normal(size=400)
    undefined = [40, 41, 42, 250]
    values[undefined] = np.nan
    valid = np.ones(400, dtype=bool)
    result = baseline_zscore(values, valid, 37)
    np.testing.assert_allclose(result, literal_baseline_zscore(values, valid, 37), rtol=1e-9)
    assert np.isnan(result[undefined]).all()
    assert np.isfinite(np.delete(result, undefined)).all()


def test_baseline_zscore_of_only_undefined_windows_is_nan():
    assert np.isnan(baseline_zscore(np.full(5, np.nan), np.ones(5, dtype=bool), 3)).all()


def test_windows_to_samples_matches_literal_average():
    rng = np.random.default_rng(4)
    values = rng.normal(size=25)
    values[[3, 4]] = np.nan
    expected = literal_windows_to_samples(values, 10, 30, 268)
    np.testing.assert_allclose(windows_to_samples(values, 10, 30, 268), expected)


def test_fill_forward_also_fills_leading_gaps():
    filled = fill_forward(np.array([np.nan, 1.0, np.nan, 3.0, np.nan]))
    assert filled.tolist() == [1.0, 1.0, 1.0, 3.0, 3.0]


def test_features_have_one_value_per_sample(spindle_signal):
    signal, sf, _ = spindle_signal
    features = A7Detector().features(signal, sf, np.ones(signal.size, dtype=bool))
    frame = features.frame()
    assert len(frame) == signal.size
    assert list(frame.columns[:5]) == [
        "time",
        "abs_sigma_power",
        "rel_sigma_power",
        "sigma_cov",
        "sigma_corr",
    ]
    assert np.isfinite(frame.drop(columns="in_context").to_numpy()).all()
    assert frame["sigma_corr"].between(-1, 1).all()


def test_detection_is_rate_independent(spindle_signal):
    from spindlebench.dsp import resample

    signal, sf, _ = spindle_signal
    native = A7Detector().detect(signal, sf)
    upsampled = A7Detector().detect(resample(signal, sf, 200.0), 200.0)
    assert len(upsampled) == len(native)
    np.testing.assert_allclose(upsampled["start"], native["start"], atol=0.02)


def test_a_flat_stretch_leaves_the_other_spindles_detected(spindle_signal):
    signal, sf, _ = spindle_signal
    dropout = signal.copy()
    start = round(83.0 * sf)
    dropout[start : start + round(0.5 * sf)] = 0.0
    clean = A7Detector().detect(signal, sf)
    detected = A7Detector().detect(dropout, sf)
    assert len(clean) > 0
    assert len(detected) == len(clean)
    np.testing.assert_allclose(detected["start"], clean["start"], atol=0.05)


def test_too_short_signals_yield_no_events():
    assert len(A7Detector().detect(np.zeros(10), 100.0)) == 0


requires_example = pytest.mark.skipif(
    not (paths.a7_example_dir() / "input" / "EEGvector.mat").exists(),
    reason="run `spindlebench download a7-example` first",
)


@pytest.mark.data
@requires_example
def test_port_reproduces_the_reference_example():
    import scipy.io as sio

    root = paths.a7_example_dir()
    signal = sio.loadmat(root / "input" / "EEGvector.mat")["dataVector"].ravel()
    reference = sio.loadmat(root / "output" / "detectionInfo_example.mat")["detInfoTS"]
    expected = pd.read_csv(root / "output" / "EventDetection_example.txt", sep="\t")
    detector = A7Detector()
    found = detector.detect(signal, 100.0)
    np.testing.assert_allclose(found["start"], (expected["start_sample"] - 1) / 100.0)
    np.testing.assert_allclose(found["end"], expected["end_sample"] / 100.0)
    assert found["in_context"].tolist() == expected["contextClassifier"].astype(bool).tolist()
    features = detector.features(signal, 100.0, np.ones(signal.size, dtype=bool))
    interior = slice(200, signal.size - 200)
    np.testing.assert_allclose(
        features.rel_sigma_power[interior], reference[interior, 1], atol=1e-9
    )
    np.testing.assert_allclose(
        features.abs_sigma_power[interior], reference[interior, 0], atol=1e-4
    )
    np.testing.assert_allclose(features.sigma_cov[interior], reference[interior, 2], atol=1e-3)
    np.testing.assert_allclose(features.sigma_corr[interior], reference[interior, 3], atol=1e-4)
