import numpy as np
import pytest

from spindlebench.detectors import RMSDetector
from spindlebench.dsp import bandpass, hilbert_envelope, welch_psd
from spindlebench.events import make_events
from spindlebench.simulation import (
    ALPHA,
    K_COMPLEX,
    MUSCLE,
    SimulationConfig,
    SpindleDistribution,
    TrialDesign,
    band_noise,
    colored_noise,
    fit_aperiodic,
    insert,
    operating_characteristics,
    paired_effects,
    place_events,
    replicate,
    run_trial,
    simulate,
    spindle_snr_db,
    waveform,
)
from spindlebench.simulation.confounders import k_complex_waveform
from spindlebench.simulation.spindles import lead_in
from spindlebench.staging import N2


@pytest.mark.parametrize("exponent", [1.0, 2.0, 2.5])
def test_colored_noise_has_the_requested_slope_and_rms(exponent):
    rng = np.random.default_rng(0)
    x = colored_noise(60_000, 100.0, exponent, rng, rms=20.0)
    assert x.std() == pytest.approx(20.0)
    freqs, psd = welch_psd(x, 100.0)
    fitted, _ = fit_aperiodic(freqs, psd, (2.0, 40.0), exclude=())
    assert fitted == pytest.approx(exponent, abs=0.1)


def test_band_noise_stays_in_band():
    x = band_noise(60_000, 100.0, (16.0, 30.0), np.random.default_rng(1), rms=5.0)
    freqs, psd = welch_psd(x, 100.0)
    inside = (freqs >= 16) & (freqs <= 30)
    assert psd[inside].sum() / psd.sum() > 0.95


def test_fit_aperiodic_ignores_excluded_peaks():
    freqs = np.linspace(0.5, 40, 200)
    psd = 100 * freqs**-2.0
    psd[(freqs > 11) & (freqs < 16)] *= 10
    exponent, offset = fit_aperiodic(freqs, psd)
    assert exponent == pytest.approx(2.0)
    assert offset == pytest.approx(2.0)


@pytest.mark.parametrize("envelope", ["hann", "gaussian"])
def test_waveform_duration_is_the_half_maximum_width(envelope):
    sf = 1000.0
    wave = waveform(0.8, 13.0, 30.0, sf, envelope)
    envelope_values = hilbert_envelope(wave)
    above = envelope_values > envelope_values.max() / 2
    assert above.sum() / sf == pytest.approx(0.8, abs=0.05)
    assert wave.max() - wave.min() == pytest.approx(30.0, rel=0.05)
    crossings = np.flatnonzero(np.diff(np.signbit(wave[above])))
    assert crossings.size / 2 / (above.sum() / sf) == pytest.approx(13.0, abs=1.0)


def test_waveform_rejects_unknown_envelopes():
    with pytest.raises(ValueError):
        waveform(1.0, 13.0, 30.0, 100.0, "box")


def test_insert_aligns_the_half_maximum_part_with_the_event():
    sf = 200.0
    events = make_events([2.0], [3.0], frequency=[13.0], amplitude=[40.0])
    x = insert(np.zeros(round(6 * sf)), sf, events)
    envelope = hilbert_envelope(x)
    above = np.flatnonzero(envelope > envelope.max() / 2) / sf
    assert above[0] == pytest.approx(2.0, abs=0.05)
    assert above[-1] == pytest.approx(3.0, abs=0.05)
    assert lead_in(1.0) == pytest.approx(0.5)


def test_insert_clips_waveforms_at_the_signal_edges():
    events = make_events([0.1, 9.5], [1.1, 10.4], frequency=[13.0, 13.0], amplitude=[40.0, 40.0])
    x = insert(np.zeros(1000), 100.0, events)
    assert np.isfinite(x).all()
    assert np.abs(x[:50]).max() > 0


def test_spindle_distribution_density_gap_and_ranges():
    rng = np.random.default_rng(3)
    distribution = SpindleDistribution(density=3.0)
    events = distribution.sample(3600.0, rng)
    assert len(events) == pytest.approx(180, abs=40)
    gaps = events["start"].to_numpy()[1:] - events["end"].to_numpy()[:-1]
    assert gaps.min() >= distribution.min_gap - 1e-9
    assert events["duration"].between(0.5, 2.0).all()
    assert events["frequency"].between(9.0, 17.0).all()
    assert events["amplitude"].min() >= 8.0
    params = distribution.sample_parameters(5000, rng)
    assert params["duration"].median() == pytest.approx(0.75, abs=0.03)
    assert params["frequency"].mean() == pytest.approx(13.3, abs=0.05)


def test_place_events_gives_up_when_there_is_no_room():
    onsets = place_events(np.full(10, 2.0), 10.0, np.random.default_rng(0), attempts=20)
    assert np.isnan(onsets).sum() >= 7


def test_k_complex_waveform_is_biphasic_with_requested_amplitude():
    wave = k_complex_waveform(0.8, 100.0, 100.0)
    assert wave.max() - wave.min() == pytest.approx(100.0)
    assert np.argmin(wave) < np.argmax(wave)


def test_simulate_is_reproducible_and_annotated():
    config = SimulationConfig(duration=120.0, alpha=ALPHA, muscle=MUSCLE, k_complex=K_COMPLEX)
    first = simulate(config, seed=5)
    second = simulate(config, seed=5)
    np.testing.assert_array_equal(first.signal, second.signal)
    assert set(first.annotations) == {"truth", "alpha", "muscle", "k_complex"}
    assert first.hypnogram.minutes(N2) == pytest.approx(2.0)
    assert first.meta["background_sigma_rms"] > 0
    assert first.id == "sim-5"
    assert not np.array_equal(first.signal, simulate(config, seed=6).signal)


def test_default_background_matches_the_dreams_calibration():
    recording = simulate(
        SimulationConfig(duration=300.0, spindles=SpindleDistribution(density=0.0)), 1
    )
    assert recording.signal.std() == pytest.approx(20.3, abs=1.0)
    sigma = bandpass(recording.signal, recording.sf, 11, 16)
    assert 3.2 < sigma.std() < 4.3


def test_with_spindles_only_changes_the_spindle_distribution():
    config = SimulationConfig().with_spindles(density=5.0)
    assert config.spindles.density == 5.0
    assert config.exponent == SimulationConfig().exponent


def test_snr_grows_with_amplitude():
    assert spindle_snr_db(40, 3.5) > spindle_snr_db(20, 3.5)
    assert spindle_snr_db(20, 3.5) == pytest.approx(20 * np.log10(20 / 2 * np.sqrt(3 / 16) / 3.5))


def test_trial_design_applies_effects_to_the_drug_night():
    design = TrialDesign(n_subjects=4, density_effect=0.5, amplitude_effect=0.1, beta_rms=2.0)
    pairs = design.subject_configs(np.random.default_rng(0))
    assert len(pairs) == 4
    for placebo, drug in pairs:
        assert drug.spindles.density == pytest.approx(placebo.spindles.density * 1.5)
        assert drug.spindles.amplitude_mean == pytest.approx(placebo.spindles.amplitude_mean * 1.1)
        assert drug.beta_rms == pytest.approx(placebo.beta_rms + 2.0)
        assert drug.background_rms == placebo.background_rms


def test_run_trial_and_effect_summaries():
    design = TrialDesign(n_subjects=4, duration=120.0, density_effect=1.0)
    detectors = {"rms": RMSDetector()}
    nights = run_trial(design, detectors, seed=1)
    assert set(nights["detector"]) == {"rms", "truth"}
    assert len(nights) == 4 * 2 * 2
    effects = paired_effects(nights).set_index("detector")
    assert effects.loc["truth", "mean_change"] > 0
    assert 0.0 <= effects.loc["rms", "p_wilcoxon"] <= 1.0
    replicates = replicate(design, detectors, n_trials=2, seed=3)
    assert replicates["trial"].nunique() == 2
    summary = operating_characteristics(replicates)
    assert set(summary["detector"]) == {"rms", "truth"}
    assert summary["rejection_rate"].between(0, 1).all()


def test_paired_effects_without_change_has_p_value_one():
    nights = run_trial(TrialDesign(n_subjects=3, duration=60.0), {}, seed=0)
    nights.loc[:, "density"] = 1.0
    assert paired_effects(nights)["p_wilcoxon"].iloc[0] == 1.0
