"""Night-to-night reliability of per-night measures.

The intraclass correlations follow Shrout and Fleiss (1979): ICC(3,1) measures consistency,
ICC(2,1) absolute agreement, and the F-based interval is given for the former.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def intraclass_correlation(ratings: np.ndarray, alpha: float = 0.05) -> dict[str, float]:
    """ICC(3,1) with its 1 - alpha interval and ICC(2,1) of an n subjects x k occasions table."""
    data = np.asarray(ratings, dtype=float)
    data = data[np.isfinite(data).all(axis=1)]
    n, k = data.shape
    if n < 3 or k < 2:
        return dict.fromkeys(
            ("icc_consistency", "icc_consistency_low", "icc_consistency_high", "icc_agreement"),
            np.nan,
        )
    grand = data.mean()
    ss_subjects = k * ((data.mean(axis=1) - grand) ** 2).sum()
    ss_occasions = n * ((data.mean(axis=0) - grand) ** 2).sum()
    ss_error = max(((data - grand) ** 2).sum() - ss_subjects - ss_occasions, 0.0)
    df_subjects, df_error = n - 1, (n - 1) * (k - 1)
    ms_subjects = ss_subjects / df_subjects
    ms_occasions = ss_occasions / (k - 1)
    ms_error = ss_error / df_error
    consistency = (ms_subjects - ms_error) / (ms_subjects + (k - 1) * ms_error)
    agreement = (ms_subjects - ms_error) / (
        ms_subjects + (k - 1) * ms_error + k * (ms_occasions - ms_error) / n
    )
    if ms_error > 0:
        f_observed = ms_subjects / ms_error
        f_low = f_observed / stats.f.ppf(1 - alpha / 2, df_subjects, df_error)
        f_high = f_observed * stats.f.ppf(1 - alpha / 2, df_error, df_subjects)
        low, high = (f_low - 1) / (f_low + k - 1), (f_high - 1) / (f_high + k - 1)
    else:
        low = high = consistency
    return {
        "icc_consistency": float(consistency),
        "icc_consistency_low": float(low),
        "icc_consistency_high": float(high),
        "icc_agreement": float(agreement),
    }
