import numpy as np
import pandas as pd
import pytest

from spindlebench.vision.compare import (
    bootstrap_delta,
    candidate_f1,
    compare,
    excerpt_wins,
    mcnemar_test,
    paired,
)


def table(keep, label, recording="r0"):
    n = len(label)
    start = np.arange(n, dtype=float)
    return pd.DataFrame(
        {
            "recording": recording,
            "start": start,
            "end": start + 0.5,
            "label": np.asarray(label, dtype=int),
            "keep": np.asarray(keep, dtype=bool),
        }
    )


def grouped(keep_rule, n_recordings=4, per=20):
    parts = []
    for r in range(n_recordings):
        label = np.arange(per) % 2
        parts.append(table(keep_rule(label), label, f"r{r}"))
    return pd.concat(parts, ignore_index=True)


def test_candidate_f1_counts_tp_fp_fn():
    keep = [1, 1, 1, 0, 0]
    label = [1, 1, 0, 1, 0]
    assert candidate_f1(np.array(keep), np.array(label)) == pytest.approx(4 / 6)


def test_candidate_f1_missed_events_lower_the_score():
    keep = np.array([1, 1, 1, 0, 0])
    label = np.array([1, 1, 0, 1, 0])
    assert candidate_f1(keep, label, missed=2) == pytest.approx(4 / 8)
    assert candidate_f1(keep, label, missed=2) < candidate_f1(keep, label)


def test_candidate_f1_perfect_keep_is_one():
    label = np.array([1, 0, 1, 0])
    assert candidate_f1(label, label) == pytest.approx(1.0)


def test_paired_places_decisions_side_by_side():
    label = [1, 0, 1]
    out = paired(table([1, 1, 0], label), table([0, 1, 1], label))
    assert out["keep_a"].tolist() == [True, True, False]
    assert out["keep_b"].tolist() == [False, True, True]


def test_paired_raises_when_candidates_differ():
    a = table([1, 0, 1], [1, 0, 1])
    b = a.copy()
    b.loc[1, "start"] = 99.0
    with pytest.raises(ValueError, match="same candidates"):
        paired(a, b)


def test_paired_raises_when_labels_differ():
    a = table([1, 0, 1], [1, 0, 1])
    b = table([1, 0, 1], [1, 1, 1])
    with pytest.raises(ValueError):
        paired(a, b)


def test_bootstrap_identical_predictions_give_zero_delta():
    a = grouped(lambda label: label == 1)
    out = bootstrap_delta(a, a.copy(), {}, n_boot=200)
    assert out["delta_f1"] == 0.0
    assert out["ci_low"] == 0.0
    assert out["ci_high"] == 0.0
    assert out["p_a_better"] == 0.0


def test_bootstrap_strictly_better_model_has_positive_delta():
    a = grouped(lambda label: label == 1)
    b = grouped(lambda label: np.ones(len(label), dtype=bool))
    out = bootstrap_delta(a, b, {"r0": 2}, n_boot=200)
    assert out["delta_f1"] > 0
    assert out["ci_low"] > 0
    assert out["ci_low"] <= out["delta_f1"] <= out["ci_high"]
    assert out["p_a_better"] > 0.95


def test_bootstrap_is_deterministic_for_a_seed():
    a = grouped(lambda label: label == 1)
    b = grouped(lambda label: np.ones(len(label), dtype=bool))
    first = bootstrap_delta(a, b, {}, n_boot=200, seed=3)
    second = bootstrap_delta(a, b, {}, n_boot=200, seed=3)
    assert first == second


def test_bootstrap_delta_matches_observed_f1_difference():
    a = grouped(lambda label: label == 1)
    b = grouped(lambda label: np.ones(len(label), dtype=bool))
    out = bootstrap_delta(a, b, {}, n_boot=50)
    label = a["label"].to_numpy()
    expected = candidate_f1(a["keep"], label) - candidate_f1(b["keep"], label)
    assert out["delta_f1"] == pytest.approx(expected)


def test_mcnemar_counts_discordant_candidates():
    label = [1] * 10
    keep_a = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
    keep_b = [1, 1, 1, 1, 0, 0, 1, 1, 1, 0]
    out = mcnemar_test(table(keep_a, label), table(keep_b, label))
    assert out["only_a_right"] == 2
    assert out["only_b_right"] == 3
    assert 0.0 < out["p_mcnemar"] <= 1.0


def test_mcnemar_p_is_one_when_models_agree():
    a = grouped(lambda label: label == 1)
    out = mcnemar_test(a, a.copy())
    assert out["only_a_right"] == 0
    assert out["only_b_right"] == 0
    assert out["p_mcnemar"] == 1.0


def scores_frame():
    rows = [
        ("r0", "a", 0.9),
        ("r0", "b", 0.5),
        ("r1", "a", 0.4),
        ("r1", "b", 0.7),
        ("r2", "a", 0.6),
        ("r2", "b", 0.6),
        ("r3", "a", 0.8),
        ("r3", "b", 0.1),
    ]
    return pd.DataFrame(rows, columns=["recording", "model", "f1"])


def test_excerpt_wins_counts_wins_losses_and_ties():
    assert excerpt_wins(scores_frame(), "a", "b") == {"a_wins": 2, "b_wins": 1, "ties": 1}


def test_excerpt_wins_swapping_models_swaps_counts():
    assert excerpt_wins(scores_frame(), "b", "a") == {"a_wins": 1, "b_wins": 2, "ties": 1}


def test_compare_returns_one_row_per_pair_with_expected_columns():
    predictions = {
        "a": grouped(lambda label: label == 1),
        "b": grouped(lambda label: np.ones(len(label), dtype=bool)),
        "c": grouped(lambda label: label == 0),
    }
    scores = scores_frame()
    scores = pd.concat(
        [scores, scores[scores["model"] == "a"].assign(model="c", f1=0.2)], ignore_index=True
    )
    out = compare(predictions, scores, [("a", "b"), ("a", "c")], {}, n_boot=50)
    assert out[["a", "b"]].values.tolist() == [["a", "b"], ["a", "c"]]
    assert list(out.columns) == [
        "a",
        "b",
        "delta_f1",
        "ci_low",
        "ci_high",
        "p_a_better",
        "only_a_right",
        "only_b_right",
        "p_mcnemar",
        "a_wins",
        "b_wins",
        "ties",
    ]
