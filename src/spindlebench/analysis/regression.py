"""Count models with exposure: spindle counts over minutes of sleep, clustered by subject.

A drug that lengthens N2 raises spindle *counts* even at an unchanged density. A Poisson
GEE with log(minutes) as offset estimates the change in *rate*, with robust errors that
absorb over-dispersion and an exchangeable correlation between a subject's two nights.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from spindlebench.analysis.paired import PLACEBO


def rate_ratio(
    frame: pd.DataFrame,
    count: str = "count",
    exposure: str = "minutes",
    subject: str = "subject",
    condition: str = "condition",
    reference: str = PLACEBO,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Drug-over-reference rate ratio of `count` per `exposure` from a Poisson GEE."""
    data = frame.loc[frame[exposure] > 0, [count, exposure, subject, condition]].copy()
    data["drug"] = (data[condition] != reference).astype(int)
    model = smf.gee(
        f"{count} ~ drug",
        groups=subject,
        data=data,
        offset=np.log(data[exposure].to_numpy(dtype=float)),
        family=sm.families.Poisson(),
        cov_struct=sm.cov_struct.Exchangeable(),
    )
    result = model.fit()
    low, high = result.conf_int(alpha).loc["drug"]
    return {
        "rate_ratio": float(np.exp(result.params["drug"])),
        "rr_low": float(np.exp(low)),
        "rr_high": float(np.exp(high)),
        "gee_p": float(result.pvalues["drug"]),
    }
