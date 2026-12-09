import numpy as np
import pandas as pd
import pytest

from spindlebench.detectors import (
    DETECTORS,
    PRIMARY,
    A7Detector,
    ConfirmedDetector,
    ConsensusDetector,
    DualThresholdDetector,
    RMSDetector,
    YASADetector,
    confirm,
    consensus,
    consensus_events,
    get_detector,
    variant_name,
    vote_fraction,
)
from spindlebench.detectors.base import (
    as_mask,
    events_from_bounds,
    peak_columns,
    runs,
    runs_containing,
)
from spindlebench.events import events_to_mask, make_events
from spindlebench.recording import Recording
from spindlebench.staging import N2, N3, WAKE, Hypnogram


def overlap_scores(found: pd.DataFrame, truth: pd.DataFrame) -> tuple[float, float]:
    hits = [
        ((found["start"] < row.end) & (found["end"] > row.start)).any()
        for row in truth.itertuples()
    ]
    real = [
        ((truth["start"] < row.end) & (truth["end"] > row.start)).any()
        for row in found.itertuples()
    ]
    recall = float(np.mean(hits))
    precision = float(np.mean(real)) if real else 0.0
    return recall, precision


def test_runs_returns_half_open_bounds():
    starts, ends = runs(np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=bool))
    assert starts.tolist() == [1, 4, 7]
    assert ends.tolist() == [3, 5, 8]


def test_runs_containing_keeps_only_seeded_runs():
    extent = np.array([1, 1, 1, 0, 1, 1, 0, 1], dtype=bool)
    seeds = np.array([0, 1, 0, 0, 0, 0, 0, 1], dtype=bool)
    starts, ends = runs_containing(extent, seeds)
    assert list(zip(starts.tolist(), ends.tolist(), strict=True)) == [(0, 3), (7, 8)]


def test_peak_columns_locate_maxima_relative_to_reference():
    feature = np.array([0.0, 1.0, 4.0, 2.0, 0.0, 3.0, 6.0])
    columns = peak_columns(np.array([0, 5]), np.array([4, 7]), feature, sf=10.0, reference=2.0)
    assert columns["peak"].tolist() == pytest.approx([0.2, 0.6])
    assert columns["strength"].tolist() == pytest.approx([2.0, 3.0])


def test_events_from_bounds_merges_then_filters_durations():
    starts = np.array([0, 60, 300])
    ends = np.array([50, 120, 310])
    events = events_from_bounds(
        starts,
        ends,
        sf=100.0,
        duration=(0.5, 2.0),
        merge_gap=0.2,
        peak=np.array([0.2, 0.9, 3.05]),
        strength=np.array([1.0, 3.0, 9.0]),
    )
    assert events[["start", "end"]].to_numpy().tolist() == [[0.0, 1.2]]
    assert events["peak"].iloc[0] == pytest.approx(0.9)
    assert events["strength"].iloc[0] == pytest.approx(3.0)


def test_as_mask_validates_length():
    assert as_mask(None, 3).tolist() == [True, True, True]
    with pytest.raises(ValueError):
        as_mask(np.ones(4, dtype=bool), 3)


@pytest.mark.parametrize("name", PRIMARY)
def test_primary_detectors_find_strong_spindles(spindle_signal, name):
    signal, sf, truth = spindle_signal
    found = DETECTORS[name].detect(signal, sf)
    recall, precision = overlap_scores(found, truth)
    assert recall >= 0.9
    assert precision >= 0.9
    assert {"start", "end", "duration", "peak"} <= set(found.columns)
    assert (found["peak"] >= found["start"] - 1e-9).all()
    assert (found["peak"] <= found["end"] + 1e-9).all()


@pytest.mark.parametrize("name", sorted(set(DETECTORS) - set(PRIMARY) - {"a7_context"}))
def test_variant_detectors_run_and_mostly_hit_spindles(spindle_signal, name):
    signal, sf, truth = spindle_signal
    found = DETECTORS[name].detect(signal, sf)
    recall, _ = overlap_scores(found, truth)
    assert recall >= 0.8


def test_a7_context_needs_a_slow_wave_dominated_spectrum(spindle_signal):
    signal, sf, _ = spindle_signal
    detector = A7Detector()
    everything = np.ones(signal.size, dtype=bool)
    flat = detector.detect(signal, sf)
    assert len(flat) > 0
    assert not flat["in_context"].any()
    assert len(get_detector("a7_context").detect(signal, sf)) == 0
    rng = np.random.default_rng(11)
    spectrum = np.fft.rfft(rng.standard_normal(signal.size))
    freqs = np.fft.rfftfreq(signal.size, 1.0 / sf)
    spectrum[(freqs < 0.5) | (freqs > 4.0)] = 0.0
    delta = np.fft.irfft(spectrum, signal.size)
    sleepy = signal + delta / delta.std() * 40.0
    assert detector.features(signal, sf, everything).in_context.mean() < 0.05
    assert detector.features(sleepy, sf, everything).in_context.mean() > 0.95


def test_detections_respect_the_mask(spindle_signal):
    signal, sf, _ = spindle_signal
    mask = np.zeros(signal.size, dtype=bool)
    mask[: signal.size // 2] = True
    found = RMSDetector().detect(signal, sf, mask=mask)
    assert len(found) > 0
    assert (found["end"] <= signal.size / sf / 2 + 1.0).all()


def test_baseline_controls_the_threshold(spindle_signal):
    signal, sf, _ = spindle_signal
    loud = signal.copy()
    loud[:1000] += 400.0 * np.sin(2 * np.pi * 13.0 * np.arange(1000) / sf)
    quiet_baseline = np.ones(signal.size, dtype=bool)
    quiet_baseline[:1000] = False
    loud_baseline = ~quiet_baseline
    detector = RMSDetector()
    with_quiet = detector.detect(loud, sf, baseline=quiet_baseline)
    with_loud = detector.detect(loud, sf, baseline=loud_baseline)
    assert len(with_loud) < len(with_quiet)


def test_duration_limits_reject_long_bursts():
    sf = 100.0
    t = np.arange(round(60 * sf)) / sf
    signal = np.random.default_rng(1).normal(0.0, 2.0, t.size)
    burst = (t > 20) & (t < 24)
    signal[burst] += 30 * np.sin(2 * np.pi * 13 * t[burst])
    assert len(RMSDetector().detect(signal, sf)) == 0
    assert len(RMSDetector(duration=(0.5, 5.0)).detect(signal, sf)) == 1


def test_signal_sd_rule_differs_from_rms_rule(spindle_signal):
    signal, sf, _ = spindle_signal
    detector = RMSDetector()
    sigma, rms = detector.envelope(signal, sf)
    everything = np.ones(signal.size, dtype=bool)
    by_rms = detector.threshold(sigma, rms, everything)
    by_signal = RMSDetector(rule="signal_sd").threshold(sigma, rms, everything)
    assert by_rms == pytest.approx(rms.mean() + 1.5 * rms.std())
    assert by_signal == pytest.approx(1.5 * sigma.std())
    with pytest.raises(ValueError):
        RMSDetector(rule="median").threshold(sigma, rms, everything)


def test_dual_threshold_edges_extend_events(spindle_signal):
    signal, sf, _ = spindle_signal
    tight = DualThresholdDetector(edge_k=2.5).detect(signal, sf)
    loose = DualThresholdDetector(edge_k=0.5).detect(signal, sf)
    assert loose["duration"].median() > tight["duration"].median()


def test_detector_on_recording_uses_hypnogram():
    sf = 100.0
    rng = np.random.default_rng(3)
    signal = rng.normal(0.0, 5.0, round(120 * sf))
    t = np.arange(signal.size) / sf
    for onset in (10.0, 40.0, 70.0, 100.0):
        window = (t >= onset) & (t < onset + 1.0)
        signal[window] += 25 * np.hanning(window.sum()) * np.sin(2 * np.pi * 13 * t[window])
    hypnogram = Hypnogram(np.array([N2, N2, WAKE, N3]), 30.0)
    recording = Recording("synthetic", signal, sf, "C3", hypnogram)
    found = RMSDetector().detect_recording(recording, stages=(N2, N3))
    assert set(np.floor(found["start"] / 30).astype(int)) <= {0, 1, 3}
    assert len(found) == 3


def test_scaled_multiplies_thresholds_and_caps_correlations():
    assert RMSDetector().scaled(2.0).k == pytest.approx(3.0)
    yasa = YASADetector().scaled(2.0)
    assert yasa.rms == pytest.approx(3.0)
    assert yasa.corr == pytest.approx(0.99)
    a7 = A7Detector().scaled(1.5)
    assert a7.sigma_corr == pytest.approx(0.99)
    assert a7.rel_sigma_power == pytest.approx(2.4)
    assert YASADetector(rel_pow=None).scaled(2.0).rel_pow is None


def test_registry_lookup_and_overrides():
    assert get_detector("rms", k=2.0).k == 2.0
    assert get_detector("rms").k == 1.5
    assert variant_name("rms", k=2.0, band=(12, 15)) == "rms:band=(12, 15),k=2.0"
    assert variant_name("a7") == "a7"
    with pytest.raises(KeyError):
        get_detector("sigma-magic")
    assert DETECTORS["yasa"].baseline_stages == ("N1", "N2", "N3")
    assert DETECTORS["a7"].baseline_stages == ("N2",)
    assert DETECTORS["rms"].baseline_stages is None


def test_params_lists_dataclass_fields():
    params = RMSDetector().params()
    assert params["band"] == (11.0, 16.0)
    assert params["rule"] == "rms_mean_sd"


def test_vote_fraction_and_consensus_follow_warby_rule():
    sf, n = 10.0, 100
    a = make_events([1.0], [3.0])
    b = make_events([2.0], [4.0])
    c = make_events([2.5], [6.0])
    d = make_events([8.0], [9.0])
    votes = vote_fraction([a, b, c, d], n, sf)
    assert votes[25] == pytest.approx(0.75)
    assert votes[15] == pytest.approx(0.25)
    events = consensus_events([a, b, c, d], n, sf, threshold=0.5)
    assert events[["start", "end"]].to_numpy().tolist() == [[2.5, 3.0]]
    assert events["agreement"].iloc[0] == pytest.approx(0.75)
    union = consensus_events([a, b, c, d], n, sf, threshold=0.0)
    assert events_to_mask(union, n, sf).sum() == 60
    with pytest.raises(ValueError):
        vote_fraction([], n, sf)


def test_consensus_detector_combines_members(spindle_signal):
    signal, sf, truth = spindle_signal
    detector = consensus()
    assert isinstance(detector, ConsensusDetector)
    found = detector.detect(signal, sf)
    recall, precision = overlap_scores(found, truth)
    assert recall >= 0.9
    assert precision >= 0.9
    assert detector.scaled(4.0).threshold == pytest.approx(0.99)


def test_confirm_keeps_events_that_overlap_a_confirmation():
    events = make_events([1.0, 5.0, 9.0], [2.0, 6.0, 10.0])
    confirmations = make_events([1.5, 9.9], [1.6, 12.0])
    assert confirm(events, confirmations)["start"].tolist() == [1.0, 9.0]
    assert len(confirm(events, make_events([], []))) == 0


def event_pairs(table):
    return set(map(tuple, table[["start", "end"]].to_numpy()))


def test_confirmed_detector_is_a_subset_of_its_primary(spindle_signal):
    signal, sf, _ = spindle_signal
    primary = DETECTORS["rms"].detect(signal, sf)
    confirmed = DETECTORS["rms_a7"].detect(signal, sf)
    assert event_pairs(confirmed) <= event_pairs(primary)
    assert len(confirmed) >= 0.9 * len(primary)
    strict = ConfirmedDetector(confirmer=RMSDetector(k=50.0))
    assert len(strict.detect(signal, sf)) == 0


def test_confirmed_detector_uses_each_member_baseline_on_recordings(spindle_signal):
    signal, sf, _ = spindle_signal
    n_epochs = int(np.ceil(signal.size / sf / 30.0))
    hypnogram = Hypnogram(np.array([N2] * n_epochs, dtype=object), 30.0)
    recording = Recording("r", signal, sf, "C3", hypnogram=hypnogram)
    expected = confirm(
        DETECTORS["rms"].detect_recording(recording), DETECTORS["a7"].detect_recording(recording)
    )
    found = DETECTORS["rms_a7"].detect_recording(recording)
    assert found[["start", "end"]].equals(expected[["start", "end"]])
