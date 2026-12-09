import numpy as np
import pandas as pd
import pytest

from spindlebench.analysis import (
    intraclass_correlation,
    night_pairs,
    reliability_summary,
    reliability_table,
)

SHROUT_FLEISS = np.array(
    [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]],
    dtype=float,
)


def two_nights(n, sd_subject, sd_night, shift=0.0, seed=0, **columns):
    rng = np.random.default_rng(seed)
    level = np.log(5.0) + sd_subject * rng.standard_normal(n)
    first = np.exp(level + sd_night * rng.standard_normal(n))
    second = np.exp(level + shift + sd_night * rng.standard_normal(n))
    frame = pd.DataFrame(
        {
            "subject": np.repeat(np.arange(n), 2),
            "night": np.tile([1, 2], n),
            "density": np.column_stack([first, second]).ravel(),
        }
    )
    return frame.assign(**columns)


def test_intraclass_correlation_matches_shrout_and_fleiss():
    icc = intraclass_correlation(SHROUT_FLEISS)
    assert icc["icc_agreement"] == pytest.approx(0.29, abs=0.005)
    assert icc["icc_consistency"] == pytest.approx(0.71, abs=0.01)
    assert icc["icc_consistency_low"] < icc["icc_consistency"] < icc["icc_consistency_high"]


def test_a_constant_shift_breaks_agreement_but_not_consistency():
    first = np.arange(1.0, 6.0)
    icc = intraclass_correlation(np.column_stack([first, first + 2.0]))
    assert icc["icc_consistency"] == pytest.approx(1.0)
    assert icc["icc_consistency_low"] == pytest.approx(1.0)
    assert icc["icc_agreement"] == pytest.approx(5.0 / 9.0)


def test_intraclass_correlation_needs_three_subjects():
    icc = intraclass_correlation(np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert all(np.isnan(value) for value in icc.values())


def test_consistency_interval_covers_the_true_value():
    covered = 0
    for seed in range(200):
        frame = two_nights(30, sd_subject=0.3, sd_night=0.15, seed=seed)
        ratings = np.log(frame["density"].to_numpy()).reshape(-1, 2)
        icc = intraclass_correlation(ratings)
        covered += icc["icc_consistency_low"] <= 0.8 <= icc["icc_consistency_high"]
    assert 0.9 <= covered / 200 <= 0.99


def test_night_pairs_keep_subjects_with_both_nights():
    frame = pd.DataFrame(
        {
            "subject": [1, 1, 2, 3, 3],
            "night": [1, 2, 1, 2, 1],
            "density": [2.0, 2.5, 3.0, 1.5, 1.0],
        }
    )
    pairs = night_pairs(frame, "density")
    assert pairs["subject"].tolist() == [1, 3]
    assert pairs[["first", "second"]].to_numpy().tolist() == [[2.0, 2.5], [1.0, 1.5]]
    with pytest.raises(ValueError, match="two nights"):
        night_pairs(frame.assign(night=[1, 2, 3, 1, 2]), "density")


def test_reliability_summary_reads_the_ratio_scale():
    summary = reliability_summary(np.array([1.0, 2.0, 4.0]), np.array([2.0, 4.0, 8.0]))
    assert summary["n"] == 3
    assert summary["gmr"] == pytest.approx(2.0)
    assert summary["log_ratio_sd"] == pytest.approx(0.0)
    assert summary["loa_low"] == pytest.approx(2.0)
    assert summary["sdc"] == pytest.approx(0.0)
    assert summary["spearman"] == pytest.approx(1.0)


def test_reliability_table_recovers_night_to_night_noise():
    frame = pd.concat(
        [
            two_nights(500, 0.3, 0.05, shift=0.05, seed=1, variant="steady"),
            two_nights(500, 0.3, 0.2, shift=0.05, seed=2, variant="noisy"),
        ]
    )
    table = reliability_table(frame, "density", by=("variant",)).set_index("variant")
    table = table.loc[["steady", "noisy"]]
    assert table["n"].tolist() == [500, 500]
    assert table.loc["steady", "gmr"] == pytest.approx(np.exp(0.05), abs=0.01)
    assert table.loc["noisy", "gmr"] == pytest.approx(np.exp(0.05), abs=0.04)
    expected_sd = np.sqrt(2.0) * np.array([0.05, 0.2])
    assert table["log_ratio_sd"].to_numpy() == pytest.approx(expected_sd, rel=0.1)
    assert table.loc["steady", "icc_consistency"] > 0.9
    assert table.loc["noisy", "icc_consistency"] < table.loc["steady", "icc_consistency"]
    assert table.loc["noisy", "sdc"] == pytest.approx(np.expm1(1.96 * expected_sd[1]), rel=0.15)
