"""The drug effect under every defensible analysis choice (a specification curve).

Each specification fixes one value per dimension (detector, channel, stage set, threshold
factor, subject set, ...). The question is not whether one analysis finds an effect but
how much the answer moves when only the detector changes, compared with other choices.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

from spindlebench.analysis.paired import compare
from spindlebench.analysis.regression import rate_ratio


def run_multiverse(
    nights: pd.DataFrame,
    dimensions: Sequence[str],
    value: str = "density",
    subject_sets: Mapping[str, Sequence[int] | None] | None = None,
    gee: bool = True,
    **options,
) -> pd.DataFrame:
    """Paired statistics (and the GEE rate ratio) for every combination of `dimensions`.

    `nights` has one row per subject, condition and specification, with `count` and
    `minutes` columns when `gee` is requested. Each subject set adds a `subjects` level.
    """
    dimensions = list(dimensions)
    frames = []
    for set_name, subjects in (subject_sets or {"all": None}).items():
        data = nights if subjects is None else nights.loc[nights["subject"].isin(subjects)]
        result = compare(data, value, by=dimensions, **options)
        if result.empty:
            continue
        result.insert(len(dimensions), "subjects", set_name)
        if gee:
            ratios = []
            for key, group in data.groupby(dimensions, sort=True, dropna=False):
                key = key if isinstance(key, tuple) else (key,)
                ratios.append({**dict(zip(dimensions, key, strict=True)), **_paired_rate(group)})
            result = result.merge(pd.DataFrame(ratios), on=dimensions, how="left")
        frames.append(result)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _paired_rate(group: pd.DataFrame) -> dict[str, float]:
    """GEE rate ratio over the subjects observed in both conditions."""
    complete = group.groupby("subject")["condition"].transform("nunique") == 2
    group = group.loc[complete]
    if group["subject"].nunique() < 2 or group["count"].sum() == 0:
        return {
            "rate_ratio": np.nan,
            "rr_low": np.nan,
            "rr_high": np.nan,
            "gee_p": np.nan,
            "gee_structure": None,
        }
    return rate_ratio(group)


def specification_curve(results: pd.DataFrame, effect: str = "pct_change") -> pd.DataFrame:
    """Specifications ordered by effect, with their rank for plotting."""
    ordered = results.sort_values(effect, kind="stable").reset_index(drop=True)
    ordered.insert(0, "rank", np.arange(len(ordered)))
    return ordered


def effect_variance(
    results: pd.DataFrame, dimensions: Sequence[str], effect: str = "pct_change"
) -> pd.DataFrame:
    """Share of the variance of `effect` across specifications explained by each dimension.

    Type II sums of squares of a main-effects model; the remainder is the interaction and
    any dimension left out.
    """
    varying = [d for d in dimensions if results[d].nunique() > 1]
    data = results.dropna(subset=[effect])
    formula = f"{effect} ~ " + " + ".join(f"C({d})" for d in varying)
    table = anova_lm(smf.ols(formula, data=data).fit(), typ=2)
    share = table["sum_sq"] / table["sum_sq"].sum()
    names = [index[2:-1] if index.startswith("C(") else index for index in table.index]
    return pd.DataFrame({"dimension": names, "share": share.to_numpy()}).sort_values(
        "share", ascending=False, ignore_index=True
    )


def multiverse_summary(
    results: pd.DataFrame, effect: str = "pct_change", p: str = "wilcoxon_p", alpha: float = 0.05
) -> dict[str, float]:
    """How many specifications agree on direction and significance."""
    values = results[effect]
    significant = results[p] < alpha
    return {
        "specifications": len(results),
        "positive": float(np.mean(values > 0)),
        "significant_positive": float(np.mean(significant & (values > 0))),
        "significant_negative": float(np.mean(significant & (values < 0))),
        "unanimous_increase": float(np.mean(results["n_increase"] == results["n"])),
        "median_effect": float(values.median()),
        "min_effect": float(values.min()),
        "max_effect": float(values.max()),
    }
