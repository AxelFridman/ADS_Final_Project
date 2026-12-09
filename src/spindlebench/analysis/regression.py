"""Count models with exposure: spindle counts over minutes of sleep, clustered by subject.

A drug that lengthens N2 raises spindle *counts* even at an unchanged density. A Poisson
GEE with log(minutes) as offset estimates the change in *rate*, with robust errors that
absorb over-dispersion and an exchangeable correlation between a subject's two nights.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from spindlebench.analysis.paired import PLACEBO

STRUCTURES = {
    "exchangeable": sm.cov_struct.Exchangeable,
    "independence": sm.cov_struct.Independence,
}


def rate_ratio(
    frame: pd.DataFrame,
    count: str = "count",
    exposure: str = "minutes",
    subject: str = "subject",
    condition: str = "condition",
    reference: str = PLACEBO,
    alpha: float = 0.05,
) -> dict[str, float | str | None]:
    """Drug-over-reference rate ratio of `count` per `exposure` from a Poisson GEE.

    The working correlation between a subject's nights is exchangeable. Its moment estimate
    is unbounded: when nearly all the variation lies between subjects it can leave (-1, 1),
    and the fit then stops without converging, at a wrong or non-finite estimate. The model
    is refitted with independent working correlation in that case, which the robust errors
    keep valid, and `gee_structure` records the structure behind the estimate.
    """
    data = frame.loc[frame[exposure] > 0, [count, exposure, subject, condition]].copy()
    data["drug"] = (data[condition] != reference).astype(int)
    offset = np.log(data[exposure].to_numpy(dtype=float))
    for name, structure in STRUCTURES.items():
        model = smf.gee(
            f"{count} ~ drug",
            groups=subject,
            data=data,
            offset=offset,
            family=sm.families.Poisson(),
            cov_struct=structure(),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = model.fit()
        if _usable(result):
            low, high = result.conf_int(alpha).loc["drug"]
            return {
                "rate_ratio": float(np.exp(result.params["drug"])),
                "rr_low": float(np.exp(low)),
                "rr_high": float(np.exp(high)),
                "gee_p": float(result.pvalues["drug"]),
                "gee_structure": name,
            }
    return {
        "rate_ratio": np.nan,
        "rr_low": np.nan,
        "rr_high": np.nan,
        "gee_p": np.nan,
        "gee_structure": None,
    }


def _usable(result) -> bool:
    """Converged to finite estimates with a working correlation inside (-1, 1)."""
    dependence = result.model.cov_struct.dep_params
    correlation = np.atleast_1d(np.asarray([] if dependence is None else dependence, dtype=float))
    estimates = np.concatenate(
        [np.asarray(result.params, dtype=float), np.asarray(result.bse, dtype=float)]
    )
    return (
        bool(result.converged)
        and bool(np.isfinite(estimates).all())
        and bool((np.abs(correlation) < 1.0).all())
    )
