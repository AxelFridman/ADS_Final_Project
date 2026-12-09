"""Night-to-night reliability of per-night measures, and their trend with age.

Two drug-free nights of the same person bound what a single-night comparison can resolve:
the spread of their log ratio is the noise that any paired drug effect has to exceed. The
intraclass correlations follow Shrout and Fleiss (1979): ICC(3,1) measures consistency,
ICC(2,1) absolute agreement, and the F-based interval is given for the former. The age
trend regresses each subject's mean log value on age; spindle density declines with age,
so a detector that misses the decline is suspect.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

Z_95 = float(stats.norm.ppf(0.975))


def _groups(frame: pd.DataFrame, by: Sequence[str]) -> Iterator[tuple[dict, pd.DataFrame]]:
    if not by:
        yield {}, frame
        return
    for key, group in frame.groupby(list(by), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        yield dict(zip(by, key, strict=True)), group


def night_pairs(
    frame: pd.DataFrame,
    value: str,
    by: Sequence[str] = (),
    subject: str = "subject",
    night: str = "night",
) -> pd.DataFrame:
    """One row per subject (within each `by` group) with `value` on its first and second night."""
    nights = sorted(pd.unique(frame[night]))
    if len(nights) != 2:
        raise ValueError(f"expected exactly two nights, found {nights}")
    wide = frame.pivot_table(index=[*by, subject], columns=night, values=value, aggfunc="mean")
    wide = wide.rename(columns={nights[0]: "first", nights[1]: "second"})
    wide = wide.dropna(subset=["first", "second"])
    wide.columns.name = None
    return wide.reset_index()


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


def reliability_summary(first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    """Agreement between paired nights of one measure.

    `gmr` is the geometric mean second/first ratio, `loa_low` and `loa_high` are the 95%
    limits of agreement of that ratio, and `sdc` is the smallest change of one subject's
    value that exceeds night-to-night noise with 95% confidence, as a fraction.
    """
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    finite = np.isfinite(first) & np.isfinite(second)
    first, second = first[finite], second[finite]
    positive = (first > 0) & (second > 0)
    log_ratio = np.log(second[positive] / first[positive])
    mean = log_ratio.mean() if log_ratio.size else np.nan
    sd = log_ratio.std(ddof=1) if log_ratio.size > 1 else np.nan
    spearman = stats.spearmanr(first, second).statistic if first.size > 2 else np.nan
    return {
        "n": int(first.size),
        "first_mean": float(first.mean()) if first.size else np.nan,
        "second_mean": float(second.mean()) if second.size else np.nan,
        "gmr": float(np.exp(mean)),
        "log_ratio_sd": float(sd),
        "loa_low": float(np.exp(mean - Z_95 * sd)),
        "loa_high": float(np.exp(mean + Z_95 * sd)),
        "sdc": float(np.exp(Z_95 * sd) - 1.0),
        "spearman": float(spearman),
        **intraclass_correlation(np.column_stack([first, second])),
    }


def reliability_table(
    frame: pd.DataFrame,
    value: str,
    by: Sequence[str] = (),
    subject: str = "subject",
    night: str = "night",
) -> pd.DataFrame:
    """`reliability_summary` of `value` across the two nights, per `by` group."""
    pairs = night_pairs(frame, value, by, subject, night)
    rows = [
        {**keys, **reliability_summary(group["first"], group["second"])}
        for keys, group in _groups(pairs, by)
    ]
    return pd.DataFrame(rows)


def _term(frame: pd.DataFrame, column: str) -> str:
    return column if pd.api.types.is_numeric_dtype(frame[column]) else f"C({column})"


def age_trend(
    frame: pd.DataFrame,
    value: str,
    by: Sequence[str] = (),
    subject: str = "subject",
    age: str = "age",
    covariates: Sequence[str] = (),
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Percent change per decade of age in each subject's geometric mean `value`.

    Nights with a non-positive value are dropped; the remaining nights of a subject are
    averaged on the log scale and regressed on age in decades (OLS), with `covariates`
    such as sex added as further terms.
    """
    data = frame.loc[frame[value] > 0, [*by, subject, age, *covariates, value]].copy()
    data["log_value"] = np.log(data[value].to_numpy(dtype=float))
    fixed = {column: (column, "first") for column in (age, *covariates)}
    subjects = (
        data.groupby([*by, subject], sort=False)
        .agg(log_value=("log_value", "mean"), **fixed)
        .reset_index()
    )
    subjects["decades"] = subjects[age] / 10.0
    formula = " + ".join(["log_value ~ decades", *(_term(subjects, c) for c in covariates)])
    rows = []
    for keys, group in _groups(subjects, by):
        fit = smf.ols(formula, data=group).fit()
        low, high = fit.conf_int(alpha).loc["decades"]
        rows.append(
            {
                **keys,
                "n": int(fit.nobs),
                "pct_per_decade": float(100.0 * np.expm1(fit.params["decades"])),
                "pct_low": float(100.0 * np.expm1(low)),
                "pct_high": float(100.0 * np.expm1(high)),
                "p": float(fit.pvalues["decades"]),
                "spearman": float(stats.spearmanr(group[age], group["log_value"]).statistic),
            }
        )
    return pd.DataFrame(rows)
