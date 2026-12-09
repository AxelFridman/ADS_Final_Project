"""Paired placebo-versus-drug statistics: one value per subject and condition.

Every test a reader of the pilot might reach for is reported side by side: the paired
t-test, the Wilcoxon signed-rank test (exact null), the sign test behind "10 of 10
subjects", a sign-flip permutation test, the Hodges-Lehmann shift with its exact
distribution-free interval, a bootstrap interval for the mean change, Cohen's d_z and the
geometric mean ratio (the change as a percentage, robust to between-subject scale).
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats

PLACEBO = "placebo"
DRUG = "temazepam"
MAX_EXACT_PERMUTATION = 16


def signed_rank_null(n: int) -> np.ndarray:
    """Exact null probabilities of the signed-rank statistic T+ = 0, 1, ..., n(n+1)/2."""
    counts = np.zeros(n * (n + 1) // 2 + 1)
    counts[0] = 1.0
    for rank in range(1, n + 1):
        shifted = np.concatenate((np.zeros(rank), counts[:-rank]))
        counts = counts + shifted
    return counts / 2.0**n


def walsh_averages(differences: np.ndarray) -> np.ndarray:
    d = np.asarray(differences, dtype=float)
    i, j = np.triu_indices(d.size)
    return np.sort((d[i] + d[j]) / 2.0)


def hodges_lehmann(differences: np.ndarray, alpha: float = 0.05) -> tuple[float, float, float]:
    """Median of Walsh averages and its exact 1 - alpha interval from the signed-rank null."""
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return np.nan, np.nan, np.nan
    walsh = walsh_averages(d)
    estimate = float(np.median(walsh))
    below = np.flatnonzero(np.cumsum(signed_rank_null(d.size)) <= alpha / 2.0)
    if below.size == 0:
        return estimate, np.nan, np.nan
    c = int(below[-1])
    return estimate, float(walsh[c]), float(walsh[walsh.size - 1 - c])


def sign_flip_pvalue(differences: np.ndarray, n_permutations: int = 20_000, seed: int = 0) -> float:
    """Two-sided p-value of the mean difference under random sign flips (exact for small n)."""
    d = np.asarray(differences, dtype=float)
    observed = abs(d.mean())
    if d.size <= MAX_EXACT_PERMUTATION:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=d.size)))
        means = np.abs(signs @ d) / d.size
        return float(np.mean(means >= observed - 1e-12))
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_permutations, d.size))
    means = np.abs(signs @ d) / d.size
    return float((np.sum(means >= observed - 1e-12) + 1) / (n_permutations + 1))


def bootstrap_interval(
    differences: np.ndarray, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile interval of the mean difference over subjects resampled with replacement."""
    d = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    low, high = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def _wilcoxon_p(d: np.ndarray) -> float:
    if np.all(d == 0):
        return 1.0
    return float(stats.wilcoxon(d).pvalue)


def _sign_p(n_up: int, n_down: int) -> float:
    if n_up + n_down == 0:
        return 1.0
    return float(stats.binomtest(n_up, n_up + n_down, 0.5).pvalue)


def _ratio_summary(placebo: np.ndarray, drug: np.ndarray, alpha: float) -> dict[str, float]:
    positive = (placebo > 0) & (drug > 0)
    log_ratio = np.log(drug[positive] / placebo[positive])
    nan = {"gmr": np.nan, "gmr_low": np.nan, "gmr_high": np.nan, "pct_change": np.nan}
    if log_ratio.size < 2:
        return nan
    mean = log_ratio.mean()
    half = stats.t.ppf(1 - alpha / 2.0, log_ratio.size - 1) * stats.sem(log_ratio)
    return {
        "gmr": float(np.exp(mean)),
        "gmr_low": float(np.exp(mean - half)),
        "gmr_high": float(np.exp(mean + half)),
        "pct_change": float(100.0 * (np.exp(mean) - 1.0)),
    }


def paired_summary(
    placebo: Sequence[float],
    drug: Sequence[float],
    alpha: float = 0.05,
    n_boot: int = 10_000,
    n_permutations: int = 20_000,
    seed: int = 0,
) -> dict[str, float]:
    """All paired statistics for aligned per-subject values (NaN pairs are dropped)."""
    placebo = np.asarray(placebo, dtype=float)
    drug = np.asarray(drug, dtype=float)
    keep = np.isfinite(placebo) & np.isfinite(drug)
    placebo, drug = placebo[keep], drug[keep]
    d = drug - placebo
    n = int(d.size)
    if n < 2:
        raise ValueError("paired statistics need at least two complete subjects")
    sd = float(d.std(ddof=1))
    n_up, n_down = int(np.sum(d > 0)), int(np.sum(d < 0))
    hl, hl_low, hl_high = hodges_lehmann(d, alpha)
    boot_low, boot_high = bootstrap_interval(d, n_boot, alpha, seed)
    t_p = float(stats.ttest_1samp(d, 0.0).pvalue) if sd > 0 else (1.0 if d.mean() == 0 else 0.0)
    return {
        "n": n,
        "placebo_mean": float(placebo.mean()),
        "drug_mean": float(drug.mean()),
        "mean_diff": float(d.mean()),
        "median_diff": float(np.median(d)),
        "sd_diff": sd,
        "dz": float(d.mean() / sd) if sd > 0 else np.nan,
        "n_increase": n_up,
        "n_decrease": n_down,
        "t_p": t_p,
        "wilcoxon_p": _wilcoxon_p(d),
        "sign_p": _sign_p(n_up, n_down),
        "perm_p": sign_flip_pvalue(d, n_permutations, seed),
        "hl": hl,
        "hl_low": hl_low,
        "hl_high": hl_high,
        "boot_low": boot_low,
        "boot_high": boot_high,
        **_ratio_summary(placebo, drug, alpha),
    }


def paired_table(
    frame: pd.DataFrame,
    value: str,
    subject: str = "subject",
    condition: str = "condition",
    conditions: tuple[str, str] = (PLACEBO, DRUG),
) -> pd.DataFrame:
    """Subjects by condition, keeping only subjects observed in both conditions."""
    wide = frame.pivot_table(index=subject, columns=condition, values=value, aggfunc="first")
    wide = wide.reindex(columns=list(conditions))
    return wide.dropna()


def compare(
    frame: pd.DataFrame,
    value: str,
    by: Sequence[str] = (),
    subject: str = "subject",
    condition: str = "condition",
    conditions: tuple[str, str] = (PLACEBO, DRUG),
    **options,
) -> pd.DataFrame:
    """`paired_summary` of `value` for every group of the `by` columns."""
    groups = frame.groupby(list(by), sort=True, dropna=False) if by else [((), frame)]
    rows = []
    for key, group in groups:
        wide = paired_table(group, value, subject, condition, conditions)
        if len(wide) < 2:
            continue
        key = key if isinstance(key, tuple) else (key,)
        summary = paired_summary(wide[conditions[0]], wide[conditions[1]], **options)
        rows.append({**dict(zip(by, key, strict=True)), "value": value, **summary})
    return pd.DataFrame(rows)


def subject_changes(
    frame: pd.DataFrame,
    value: str,
    by: Sequence[str] = (),
    subject: str = "subject",
    condition: str = "condition",
    conditions: tuple[str, str] = (PLACEBO, DRUG),
) -> pd.DataFrame:
    """One row per group and subject: both values, their difference and log ratio."""
    groups = frame.groupby(list(by), sort=True, dropna=False) if by else [((), frame)]
    frames = []
    for key, group in groups:
        wide = paired_table(group, value, subject, condition, conditions)
        key = key if isinstance(key, tuple) else (key,)
        placebo, drug = wide[conditions[0]], wide[conditions[1]]
        with np.errstate(divide="ignore", invalid="ignore"):
            log_ratio = np.log(drug / placebo).where((placebo > 0) & (drug > 0))
        changes = pd.DataFrame(
            {
                subject: wide.index,
                conditions[0]: placebo.to_numpy(),
                conditions[1]: drug.to_numpy(),
                "diff": (drug - placebo).to_numpy(),
                "log_ratio": log_ratio.to_numpy(),
            }
        )
        for name, level in reversed(list(zip(by, key, strict=True))):
            changes.insert(0, name, level)
        frames.append(changes)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
