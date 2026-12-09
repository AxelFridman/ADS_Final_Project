import numpy as np
import pytest

from spindlebench import dsp

SF = 100.0


def tone(freq, seconds=20.0, amplitude=1.0, sf=SF):
    t = np.arange(int(seconds * sf)) / sf
    return amplitude * np.sin(2 * np.pi * freq * t)


@pytest.mark.parametrize("method", ["fir", "iir"])
def test_bandpass_keeps_in_band_and_rejects_out_of_band(method):
    inside = dsp.bandpass(tone(13.0), SF, 11, 16, method=method)
    outside = dsp.bandpass(tone(3.0) + tone(35.0), SF, 11, 16, method=method)
    core = slice(300, -300)
    assert np.std(inside[core]) == pytest.approx(np.std(tone(13.0)[core]), rel=0.05)
    assert np.std(outside[core]) < 0.05


def test_bandpass_rejects_unknown_method():
    with pytest.raises(ValueError):
        dsp.bandpass(tone(13.0), SF, 11, 16, method="magic")


def test_moving_rms_of_sine_is_amplitude_over_sqrt_two():
    rms = dsp.moving_rms(tone(13.0, amplitude=10.0), SF, window=0.2)
    assert np.median(rms) == pytest.approx(10.0 / np.sqrt(2), rel=0.05)


def test_hilbert_envelope_tracks_constant_amplitude():
    envelope = dsp.hilbert_envelope(tone(12.0, amplitude=5.0))
    assert np.median(envelope[200:-200]) == pytest.approx(5.0, rel=0.02)


def test_moving_correlation_detects_shared_component():
    rng = np.random.default_rng(0)
    shared = tone(13.0)
    noisy = shared + 0.1 * rng.standard_normal(shared.size)
    unrelated = rng.standard_normal(shared.size)
    assert np.median(dsp.moving_correlation(shared, noisy, SF, 0.3)) > 0.9
    assert abs(np.median(dsp.moving_correlation(shared, unrelated, SF, 0.3))) < 0.2
    assert np.all(np.abs(dsp.moving_correlation(shared, np.zeros_like(shared), SF, 0.3)) <= 1)


def test_zscore_uses_masked_statistics():
    x = np.concatenate([np.zeros(50), np.full(50, 10.0)])
    mask = np.zeros(100, dtype=bool)
    mask[:50] = True
    mask[50:60] = True
    z = dsp.zscore(x, mask)
    mean, std = dsp.masked_mean_std(x, mask)
    assert z[0] == pytest.approx(-mean / std)
    with pytest.raises(ValueError):
        dsp.masked_mean_std(x, np.zeros(100, dtype=bool))


def test_resample_changes_length_and_keeps_tone():
    x = tone(10.0, seconds=10.0, sf=200.0)
    y = dsp.resample(x, 200.0, 100.0)
    assert y.size == 1000
    freqs, psd = dsp.welch_psd(y, 100.0)
    assert freqs[np.argmax(psd)] == pytest.approx(10.0, abs=0.3)
    assert dsp.resample(x, 200.0, 200.0) is not x


def test_welch_psd_with_mask_and_band_power():
    x = tone(13.0, seconds=60.0, amplitude=4.0)
    mask = np.ones(x.size, dtype=bool)
    mask[:1000] = False
    freqs, psd = dsp.welch_psd(x, SF, segment=4.0, mask=mask)
    assert freqs[np.argmax(psd)] == pytest.approx(13.0, abs=0.3)
    assert dsp.band_power(freqs, psd, (11, 16)) == pytest.approx(8.0, rel=0.1)
    with pytest.raises(ValueError):
        dsp.welch_psd(x, SF, segment=4.0, mask=np.zeros(x.size, dtype=bool))


@pytest.mark.parametrize("average", ["mean", "median"])
def test_masked_welch_equals_scipy_with_linear_detrending(average):
    from scipy import signal as sps

    x = np.random.default_rng(0).standard_normal(round(300 * SF))
    _, ours = dsp.welch_psd(x, SF, 4.0, np.ones(x.size, dtype=bool), average=average)
    _, reference = sps.welch(x, SF, nperseg=400, detrend="linear", average=average)
    assert ours == pytest.approx(reference, rel=1e-9)
    assert dsp.welch_psd(x, SF, 4.0, average=average)[1] == pytest.approx(reference, rel=1e-9)


def test_median_welch_resists_a_burst_artifact():
    x = np.random.default_rng(1).standard_normal(round(300 * SF))
    x[10_000:10_400] += 200.0 * np.random.default_rng(2).standard_normal(400)
    mask = np.ones(x.size, dtype=bool)
    _, mean_psd = dsp.welch_psd(x, SF, 4.0, mask, average="mean")
    _, median_psd = dsp.welch_psd(x, SF, 4.0, mask, average="median")
    white = 2.0 / SF
    assert np.median(median_psd[1:-1]) == pytest.approx(white, rel=0.15)
    assert np.median(mean_psd[1:-1]) > 10 * white
    with pytest.raises(ValueError, match="average"):
        dsp.welch_psd(x, SF, average="max")
    assert dsp.median_bias(1) == 1.0
