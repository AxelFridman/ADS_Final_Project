"""Paired comparisons of two candidate classifiers judged on the same candidates.

F1 here is computed from candidate labels: a kept spindle candidate is a TP, a kept non-spindle
an FP, and a rejected spindle or a gold event without any candidate an FN. It approximates
re-matching the kept events to the gold standard, and it is what the bootstrap resamples.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar

from spindlebench.evaluation.metrics import counts_to_scores


def candidate_f1(keep: np.ndarray, label: np.ndarray, missed: int = 0) -> float:
    keep = np.asarray(keep, dtype=bool)
    label = np.asarray(label, dtype=bool)
    tp = int((keep & label).sum())
    fp = int((keep & ~label).sum())
    fn = int((label & ~keep).sum()) + int(missed)
    return counts_to_scores(tp, fp, fn)["f1"]


def paired(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Keep decisions of two prediction tables on identical candidates, side by side."""
    keys = ["recording", "start", "end", "label"]
    if not a[keys].reset_index(drop=True).equals(b[keys].reset_index(drop=True)):
        raise ValueError("the two prediction tables do not judge the same candidates")
    out = a[keys].reset_index(drop=True)
    out["keep_a"] = a["keep"].to_numpy(dtype=bool)
    out["keep_b"] = b["keep"].to_numpy(dtype=bool)
    return out


def bootstrap_delta(
    a: pd.DataFrame,
    b: pd.DataFrame,
    missed: Mapping[str, int],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """F1(a) − F1(b) with a two-level bootstrap: excerpts, then candidates within each excerpt."""
    pair = paired(a, b)
    label = pair["label"].to_numpy(dtype=bool)
    keep_a, keep_b = pair["keep_a"].to_numpy(), pair["keep_b"].to_numpy()
    groups = {
        g: np.flatnonzero(pair["recording"].to_numpy() == g) for g in pd.unique(pair["recording"])
    }
    names = list(groups)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        chosen = rng.choice(len(names), len(names), replace=True)
        rows = np.concatenate([rng.choice(groups[names[j]], groups[names[j]].size) for j in chosen])
        lost = sum(missed.get(names[j], 0) for j in chosen)
        deltas[i] = candidate_f1(keep_a[rows], label[rows], lost) - candidate_f1(
            keep_b[rows], label[rows], lost
        )
    total = sum(missed.get(g, 0) for g in names)
    observed = candidate_f1(keep_a, label, total) - candidate_f1(keep_b, label, total)
    low, high = np.quantile(deltas, [0.025, 0.975])
    return {
        "delta_f1": observed,
        "ci_low": float(low),
        "ci_high": float(high),
        "p_a_better": float((deltas > 0).mean()),
    }


def mcnemar_test(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, float]:
    """Exact McNemar test on candidates that exactly one of the two classifiers gets right."""
    pair = paired(a, b)
    label = pair["label"].to_numpy(dtype=bool)
    right_a = pair["keep_a"].to_numpy() == label
    right_b = pair["keep_b"].to_numpy() == label
    only_a = int((right_a & ~right_b).sum())
    only_b = int((~right_a & right_b).sum())
    table = [[int((right_a & right_b).sum()), only_a], [only_b, int((~right_a & ~right_b).sum())]]
    return {"only_a_right": only_a, "only_b_right": only_b, "p_mcnemar": mcnemar(table).pvalue}


def excerpt_wins(scores: pd.DataFrame, a: str, b: str, column: str = "f1") -> dict[str, int]:
    """On how many recordings model `a` scores higher, lower or the same as model `b`."""
    table = scores.pivot(index="recording", columns="model", values=column)
    diff = (table[a] - table[b]).round(6)
    return {
        "a_wins": int((diff > 0).sum()),
        "b_wins": int((diff < 0).sum()),
        "ties": int((diff == 0).sum()),
    }


def compare(
    predictions: Mapping[str, pd.DataFrame],
    scores: pd.DataFrame,
    pairs: list[tuple[str, str]],
    missed: Mapping[str, int],
    n_boot: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """One row per (a, b) pair: bootstrap ΔF1 with its 95 % CI, McNemar and per-excerpt wins."""
    rows = []
    for a, b in pairs:
        rows.append(
            {
                "a": a,
                "b": b,
                **bootstrap_delta(predictions[a], predictions[b], missed, n_boot, seed),
                **mcnemar_test(predictions[a], predictions[b]),
                **excerpt_wins(scores, a, b),
            }
        )
    return pd.DataFrame(rows)
