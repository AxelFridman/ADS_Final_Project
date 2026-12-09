import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from spindlebench.analysis import (
    bootstrap_interval,
    compare,
    complete_subjects,
    describe_events,
    effect_variance,
    event_stages,
    hodges_lehmann,
    multiverse_summary,
    night_summary,
    paired_summary,
    paired_table,
    pilot_subjects,
    rate_ratio,
    run_multiverse,
    sign_flip_pvalue,
    signed_rank_null,
    specification_curve,
    spectral_summary,
    stage_spectrum,
    subject_changes,
    subject_sets,
)
from spindlebench.events import make_events
from spindlebench.recording import Recording
from spindlebench.staging import N2, N3, WAKE, Hypnogram


@pytest.mark.parametrize("n", [1, 5, 12, 22])
def test_signed_rank_null_is_a_symmetric_distribution(n):
    pmf = signed_rank_null(n)
    assert pmf.size == n * (n + 1) // 2 + 1
    assert pmf.sum() == pytest.approx(1.0)
    assert pmf == pytest.approx(pmf[::-1])


@pytest.mark.parametrize("seed", range(6))
def test_signed_rank_null_reproduces_scipy_exact_pvalues(seed):
    rng = np.random.default_rng(seed)
    d = rng.normal(0.4, 1.0, 9 + seed)
    t_plus = int(stats.rankdata(np.abs(d))[d > 0].sum())
    cdf = np.cumsum(signed_rank_null(d.size))
    lower = cdf[t_plus]
    upper = 1.0 - (cdf[t_plus - 1] if t_plus > 0 else 0.0)
    ours = min(1.0, 2.0 * min(lower, upper))
    assert ours == pytest.approx(stats.wilcoxon(d, method="exact").pvalue)


def test_hodges_lehmann_is_the_median_of_walsh_averages():
    d = np.array([1.0, 3.0, -2.0, 5.0])
    walsh = [(a + b) / 2 for a, b in itertools.combinations_with_replacement(d, 2)]
    assert hodges_lehmann(d)[0] == pytest.approx(np.median(walsh))
    assert np.isnan(hodges_lehmann(d)[1])
    assert np.isnan(hodges_lehmann(np.array([]))[0])


@pytest.mark.parametrize("seed", range(20))
def test_hodges_lehmann_interval_inverts_the_exact_wilcoxon_test(seed):
    rng = np.random.default_rng(seed)
    d = rng.normal(rng.uniform(-0.8, 0.8), 1.0, 10 + seed % 7)
    _, low, high = hodges_lehmann(d, alpha=0.05)
    rejected = stats.wilcoxon(d, method="exact").pvalue <= 0.05
    assert rejected == (not low <= 0.0 <= high)


def test_sign_flip_pvalue_is_exact_for_small_samples():
    assert sign_flip_pvalue(np.array([1.0, 2.0, 3.0, 4.0])) == pytest.approx(2 / 16)
    assert sign_flip_pvalue(np.array([1.0, -1.0, 1.0, -1.0])) == pytest.approx(1.0)


def test_sign_flip_pvalue_by_monte_carlo_for_large_samples():
    rng = np.random.default_rng(2)
    strong = sign_flip_pvalue(rng.normal(2.0, 1.0, 20), n_permutations=5000)
    assert strong == pytest.approx(1 / 5001)
    null = [
        sign_flip_pvalue(rng.normal(0.0, 1.0, 20), n_permutations=2000, seed=s) for s in range(40)
    ]
    assert 0.3 < np.mean(null) < 0.7


def test_bootstrap_interval_brackets_the_mean():
    d = np.random.default_rng(3).normal(1.0, 1.0, 30)
    low, high = bootstrap_interval(d, n_boot=4000)
    assert low < d.mean() < high
    assert high - low == pytest.approx(2 * 1.96 * d.std(ddof=1) / np.sqrt(30), rel=0.25)


def test_paired_summary_of_a_uniform_twenty_percent_increase():
    placebo = np.random.default_rng(4).uniform(2.0, 4.0, 10)
    summary = paired_summary(placebo, placebo * 1.2)
    assert summary["n"] == 10
    assert summary["n_increase"] == 10
    assert summary["gmr"] == pytest.approx(1.2)
    assert summary["pct_change"] == pytest.approx(20.0)
    assert summary["sign_p"] == pytest.approx(2.0**-9)
    assert summary["wilcoxon_p"] == pytest.approx(2.0**-9)
    assert summary["perm_p"] == pytest.approx(2.0**-9)
    assert summary["hl_low"] <= summary["hl"] <= summary["hl_high"]


def test_paired_summary_drops_incomplete_pairs_and_handles_no_change():
    summary = paired_summary([1.0, 2.0, np.nan, 4.0], [1.0, 2.0, 5.0, 4.0])
    assert summary["n"] == 3
    assert summary["wilcoxon_p"] == 1.0
    assert summary["sign_p"] == 1.0
    assert summary["t_p"] == 1.0
    assert np.isnan(summary["dz"])
    with pytest.raises(ValueError, match="two complete"):
        paired_summary([1.0], [2.0])


def test_paired_summary_ratio_ignores_non_positive_values():
    summary = paired_summary([0.0, 1.0, 2.0, 4.0], [1.0, 2.0, 4.0, 8.0])
    assert summary["gmr"] == pytest.approx(2.0)


def nights_frame(effects, n_subjects=12, seed=0, minutes_effect=1.0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(2.0, 5.0, n_subjects)
    rows = []
    for detector, effect in effects.items():
        scale = {"a": 1.0, "b": 0.6, "c": 1.4}.get(detector, 1.0)
        for subject in range(1, n_subjects + 1):
            for condition, factor in (("placebo", 1.0), ("temazepam", effect)):
                noise = np.exp(rng.normal(0.0, 0.05))
                minutes = 200.0 * (minutes_effect if condition == "temazepam" else 1.0)
                density = base[subject - 1] * scale * factor * noise
                rows.append(
                    {
                        "detector": detector,
                        "subject": subject,
                        "condition": condition,
                        "density": density,
                        "minutes": minutes,
                        "count": round(density * minutes),
                    }
                )
    return pd.DataFrame(rows)


def test_paired_table_keeps_complete_subjects_only():
    frame = nights_frame({"a": 1.1}).query("not (subject == 3 and condition == 'temazepam')")
    wide = paired_table(frame, "density")
    assert list(wide.columns) == ["placebo", "temazepam"]
    assert 3 not in wide.index
    assert len(wide) == 11


def test_compare_reports_each_group():
    result = compare(nights_frame({"a": 1.3, "b": 1.0}), "density", by=["detector"], n_boot=500)
    assert result["detector"].tolist() == ["a", "b"]
    assert result.loc[0, "pct_change"] == pytest.approx(30.0, abs=5.0)
    assert abs(result.loc[1, "pct_change"]) < 5.0
    assert result.loc[0, "wilcoxon_p"] < 0.01
    assert (result["value"] == "density").all()


def test_subject_changes_have_one_row_per_group_and_subject():
    frame = nights_frame({"a": 1.3, "b": 1.0}, n_subjects=5)
    frame.loc[(frame["detector"] == "b") & (frame["subject"] == 1), "density"] = 0.0
    changes = subject_changes(frame, "density", by=["detector"])
    assert len(changes) == 10
    assert list(changes.columns[:2]) == ["detector", "subject"]
    first_b = changes.loc[(changes["detector"] == "b") & (changes["subject"] == 1)].iloc[0]
    assert np.isnan(first_b["log_ratio"])
    a = changes.loc[changes["detector"] == "a"]
    assert np.exp(a["log_ratio"].mean()) == pytest.approx(1.3, rel=0.05)


def test_rate_ratio_recovers_a_change_in_rate():
    rng = np.random.default_rng(5)
    rows = []
    for subject in range(30):
        rate = rng.uniform(1.0, 4.0)
        for condition, ratio, minutes in (("placebo", 1.0, 200.0), ("temazepam", 1.5, 260.0)):
            rows.append(
                {
                    "subject": subject,
                    "condition": condition,
                    "minutes": minutes,
                    "count": rng.poisson(rate * ratio * minutes),
                }
            )
    result = rate_ratio(pd.DataFrame(rows))
    assert result["rr_low"] < 1.5 < result["rr_high"]
    assert result["gee_p"] < 1e-6
    assert result["gee_structure"] == "exchangeable"


def test_rate_ratio_refits_independently_when_the_exchangeable_fit_breaks_down():
    rng = np.random.default_rng(0)
    rows = []
    for subject in range(22):
        rate = np.exp(rng.uniform(np.log(0.25), np.log(6.0)))
        rise = 1.0 + 1.6 / rate**0.9
        nights = (
            ("placebo", 1.0, rng.uniform(100, 330)),
            ("temazepam", rise, rng.uniform(120, 320)),
        )
        for condition, ratio, minutes in nights:
            rows.append(
                {
                    "subject": subject,
                    "condition": condition,
                    "minutes": round(minutes, 1),
                    "count": int(rng.poisson(rate * ratio * minutes)),
                }
            )
    frame = pd.DataFrame(rows)
    pooled = frame.groupby("condition")[["count", "minutes"]].sum()
    rates = pooled["count"] / pooled["minutes"]
    result = rate_ratio(frame)
    assert result["gee_structure"] == "independence"
    assert result["rate_ratio"] == pytest.approx(rates["temazepam"] / rates["placebo"], rel=1e-6)
    assert result["rr_low"] < result["rate_ratio"] < result["rr_high"]


def test_longer_n2_raises_counts_but_not_the_rate_ratio():
    frame = nights_frame({"a": 1.0}, n_subjects=20, minutes_effect=1.3)
    counts = compare(frame, "count", n_boot=200).iloc[0]
    assert counts["pct_change"] == pytest.approx(30.0, abs=3.0)
    assert counts["n_increase"] == 20
    assert rate_ratio(frame)["rate_ratio"] == pytest.approx(1.0, abs=0.03)


def staged_recording():
    sf = 100.0
    stages = np.array([N2, N3, WAKE, N2], dtype=object)
    t = np.arange(round(120 * sf)) / sf
    rng = np.random.default_rng(6)
    signal = rng.standard_normal(t.size) + 3.0 * np.sin(2 * np.pi * 13.0 * t)
    signal[6000:9000] += 40.0 * np.sin(2 * np.pi * 5.0 * t[6000:9000])
    return Recording("night", signal, sf, "Cz", hypnogram=Hypnogram(stages, 30.0))


def test_event_stages_use_the_midpoint_and_mark_outside_as_unknown():
    recording = staged_recording()
    events = make_events([10.0, 29.0, 45.0, 95.0, 130.0], [11.0, 32.0, 46.0, 96.0, 131.0])
    assert event_stages(events, recording).tolist() == [N2, N3, N3, N2, "UNK"]
    no_hypnogram = Recording("x", recording.signal, recording.sf, "Cz")
    assert event_stages(events, no_hypnogram).tolist() == ["UNK"] * 5


def test_night_summary_counts_density_and_characteristics_by_stage_set():
    recording = staged_recording()
    events = make_events([10.0, 20.0, 40.0, 70.0, 100.0], [11.0, 21.0, 41.0, 71.0, 101.0])
    described = describe_events(events, recording)
    assert described["stage"].tolist() == [N2, N2, N3, WAKE, N2]
    assert described["frequency"].to_numpy() == pytest.approx(13.0, abs=0.5)
    summary = night_summary(described, recording).set_index("stage_set")
    assert summary.loc["N2", "count"] == 3
    assert summary.loc["N2", "minutes"] == pytest.approx(1.0)
    assert summary.loc["N2", "density"] == pytest.approx(3.0)
    assert summary.loc["NREM", "count"] == 4
    assert summary.loc["NREM", "density"] == pytest.approx(4 / 1.5)
    assert summary.loc["N2", "duration"] == pytest.approx(1.0)


def test_night_summary_without_events_leaves_means_undefined():
    recording = staged_recording()
    described = describe_events(make_events([], []), recording)
    summary = night_summary(described, recording)
    assert summary["count"].tolist() == [0, 0]
    assert summary["amplitude"].isna().all()


def test_stage_spectrum_ignores_other_stages_and_finds_the_sigma_peak():
    recording = staged_recording()
    freqs, psd = stage_spectrum(recording, (N2,), average="mean")
    five = np.argmin(np.abs(freqs - 5.0))
    assert psd[five] < 1.0
    summary = spectral_summary(freqs, psd)
    assert summary["sigma_peak_frequency"] == pytest.approx(13.0, abs=0.3)
    assert summary["sigma_peak_height"] > 1.0
    bands = [summary[f"rel_{b}"] for b in ("delta", "theta", "alpha", "sigma", "beta")]
    assert sum(bands) == pytest.approx(1.0, abs=1e-9)
    assert summary["rel_sigma"] > 0.5


def test_run_multiverse_separates_detectors_and_subject_sets():
    nights = nights_frame({"a": 1.3, "b": 1.0, "c": 1.15}, n_subjects=14)
    nights["channel"] = "Fpz-Cz"
    nights = pd.concat([nights, nights.assign(channel="Pz-Oz")], ignore_index=True)
    sets = {"pilot": list(range(1, 11)), "all": None}
    results = run_multiverse(nights, ["detector", "channel"], subject_sets=sets, n_boot=200)
    assert len(results) == 3 * 2 * 2
    assert {"rate_ratio", "gee_p", "subjects"} <= set(results.columns)
    pilot_a = results.query("detector == 'a' and subjects == 'pilot'")
    assert (pilot_a["n"] == 10).all()
    assert pilot_a["rate_ratio"].to_numpy() == pytest.approx(1.3, abs=0.05)
    curve = specification_curve(results)
    assert curve["pct_change"].is_monotonic_increasing
    assert curve["rank"].tolist() == list(range(len(curve)))
    variance = effect_variance(results, ["detector", "channel", "subjects"]).set_index("dimension")
    assert variance.loc["detector", "share"] > 0.9
    summary = multiverse_summary(results)
    assert summary["specifications"] == 12
    assert summary["significant_positive"] == pytest.approx(8 / 12)


def test_cohort_subject_sets():
    records = pd.DataFrame(
        {
            "subject": [1, 1, 2, 2, 4, 5, 5] + [s for s in range(6, 16) for _ in range(2)],
            "condition": ["placebo", "temazepam"] * 2
            + ["placebo"]
            + ["placebo", "temazepam"]
            + ["placebo", "temazepam"] * 10,
        }
    )
    assert 4 not in complete_subjects(records)
    assert pilot_subjects(records) == [1, 2, 5, 6, 7, 8, 9, 10, 11, 12]
    sets = subject_sets(records)
    assert sets["pilot"] == pilot_subjects(records)
    assert len(sets["all"]) == 13
