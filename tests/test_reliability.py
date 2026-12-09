import numpy as np
import pandas as pd
import pytest

from spindlebench.analysis import (
    intraclass_correlation,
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
