import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score, matthews_corrcoef

from spindlebench.datasets import dreams
from spindlebench.detectors import RMSDetector
from spindlebench.evaluation import (
    best_parameter,
    event_scores,
    gold_standard,
    gold_standards,
    iou_sweep,
    leave_one_out,
    match_events,
    overlap_pairs,
    pairwise_agreement,
    pool,
    pooled_curve,
    pooled_pairwise_agreement,
    sample_scores,
    score_detector,
    score_many,
    sweep_counts,
)
from spindlebench.events import events_to_mask, make_events
from spindlebench.recording import Recording
from spindlebench.staging import N2, N3, WAKE, Hypnogram


def events(*bounds):
    starts, ends = zip(*bounds, strict=True) if bounds else ((), ())
    return make_events(starts, ends)


def brute_force_pairs(gold, detected):
    rows = []
    for i, g in gold.iterrows():
        for j, d in detected.iterrows():
            inter = min(g.end, d.end) - max(g.start, d.start)
            if inter > 0:
                union = (g.end - g.start) + (d.end - d.start) - inter
                rows.append((i, j, inter / union))
    return rows


@pytest.mark.parametrize("seed", range(5))
def test_overlap_pairs_match_brute_force(seed):
    rng = np.random.default_rng(seed)
    starts = rng.uniform(0, 100, 40)
    gold = make_events(starts, starts + rng.uniform(0.3, 2.5, 40))
    starts = rng.uniform(0, 100, 50)
    detected = make_events(starts, starts + rng.uniform(0.1, 6.0, 50))
    pairs = overlap_pairs(gold, detected)
    expected = brute_force_pairs(gold, detected)
    got = list(zip(pairs["gold"], pairs["detected"], pairs["iou"], strict=True))
    assert len(got) == len(expected)
    for (gi, dj, iou), (ei, ej, eiou) in zip(got, expected, strict=True):
        assert (gi, dj) == (ei, ej)
        assert iou == pytest.approx(eiou)


def test_overlap_pairs_handle_empty_tables():
    assert len(overlap_pairs(events(), events((0, 1)))) == 0
    assert len(overlap_pairs(events((0, 1)), events((2, 3)))) == 0


def test_one_to_one_matching_counts():
    gold = events((0, 1), (5, 6), (10, 11))
    detected = events((0.1, 1.1), (5.5, 6.5), (20, 21))
    matching = match_events(gold, detected)
    assert (matching.tp, matching.fp, matching.fn) == (2, 1, 1)
    assert matching.precision == pytest.approx(2 / 3)
    assert matching.recall == pytest.approx(2 / 3)
    assert matching.f1 == pytest.approx(2 / 3)
    assert matching.gold_matched().tolist() == [True, True, False]
    assert matching.detected_matched().tolist() == [True, True, False]


def test_threshold_is_strict():
    gold = events((0.0, 1.0))
    detected = events((0.8, 1.8))
    iou = overlap_pairs(gold, detected)["iou"].iloc[0]
    assert match_events(gold, detected, threshold=iou).tp == 0
    assert match_events(gold, detected, threshold=iou - 1e-9).tp == 1


def test_one_detection_cannot_match_two_events():
    gold = events((0, 1), (1.2, 2.0))
    detected = events((0, 2))
    matching = match_events(gold, detected)
    assert matching.tp == 1
    assert matching.pairs["gold"].tolist() == [0]


def test_second_round_recovers_one_sided_best_matches():
    gold = events((0.0, 1.0), (1.0, 1.6))
    detected = events((0.1, 1.5), (1.3, 2.0))
    matching = match_events(gold, detected)
    assert matching.tp == 2
    assert sorted(zip(matching.pairs["gold"], matching.pairs["detected"], strict=True)) == [
        (0, 0),
        (1, 1),
    ]


def test_ties_go_to_the_lowest_index():
    gold = events((0.0, 1.0))
    detected = events((-0.5, 0.5), (0.5, 1.5))
    assert match_events(gold, detected).pairs["detected"].tolist() == [0]


def test_empty_inputs_give_nan_scores():
    matching = match_events(events(), events())
    assert np.isnan(matching.f1)
    assert match_events(events((0, 1)), events()).recall == 0.0


def test_event_scores_report_timing_errors():
    gold = events((0, 1), (5, 6))
    detected = events((0.1, 1.2), (5.1, 6.2))
    scores = event_scores(gold, detected)
    assert scores["f1"] == 1.0
    assert scores["onset_error"] == pytest.approx(0.1)
    assert scores["offset_error"] == pytest.approx(0.2)
    assert scores["duration_error"] == pytest.approx(0.1)
    assert np.isnan(event_scores(gold, events())["onset_error"])


def test_sample_scores_agree_with_sklearn():
    rng = np.random.default_rng(0)
    starts = np.arange(0, 90, 6.0)
    gold = make_events(starts, starts + rng.uniform(0.5, 2, starts.size))
    shifted = starts + rng.uniform(-0.5, 0.5, starts.size)
    detected = make_events(shifted, shifted + rng.uniform(0.5, 2, starts.size))
    sf, n = 10.0, 1000
    mask = np.ones(n, dtype=bool)
    mask[:100] = False
    scores = sample_scores(gold, detected, n, sf, mask)
    truth = events_to_mask(gold, n, sf)[mask]
    guess = events_to_mask(detected, n, sf)[mask]
    assert scores["sample_kappa"] == pytest.approx(cohen_kappa_score(truth, guess))
    assert scores["sample_mcc"] == pytest.approx(matthews_corrcoef(truth, guess))
    assert scores["sample_tp"] + scores["sample_fn"] == truth.sum()


def test_iou_sweep_f1_never_increases():
    rng = np.random.default_rng(2)
    starts = np.arange(0, 200, 7.0)
    gold = make_events(starts, starts + 1.0)
    shifted = starts + rng.uniform(-0.6, 0.6, starts.size)
    detected = make_events(shifted, shifted + rng.uniform(0.5, 1.5, starts.size))
    sweep = iou_sweep(gold, detected, np.linspace(0.05, 0.9, 18))
    assert (np.diff(sweep["f1"].to_numpy()) <= 1e-12).all()


def test_pool_sums_counts_before_scoring():
    frame = pd.DataFrame(
        {
            "detector": ["a", "a", "b"],
            "tp": [8, 2, 5],
            "fp": [2, 8, 0],
            "fn": [0, 0, 5],
            "n_gold": [8, 2, 10],
            "n_detected": [10, 10, 5],
        }
    )
    pooled = pool(frame, "detector").set_index("detector")
    assert pooled.loc["a", "precision"] == pytest.approx(0.5)
    assert pooled.loc["a", "count_ratio"] == pytest.approx(2.0)
    assert pooled.loc["b", "f1"] == pytest.approx(2 * 5 / (2 * 5 + 5))
    assert pool(frame)["tp"].iloc[0] == 15


def two_expert_recording(with_second=True):
    sf = 10.0
    stages = np.array([N2, WAKE, WAKE, N2, N2, N2, N3, N3, N3, N3])
    annotations = {"expert1": events((10, 11), (50, 51), (100, 101))}
    windows = {"expert1": (0.0, 120.0)}
    if with_second:
        annotations["expert2"] = events((10.5, 11.5), (70, 71), (150, 151))
        windows["expert2"] = (0.0, 300.0)
    return Recording(
        "r1",
        np.zeros(3000),
        sf,
        "C3",
        Hypnogram(stages, 30.0),
        annotations,
        {"scored_windows": windows},
    )


def test_union_gold_merges_overlapping_marks_within_the_common_window():
    target = gold_standard(two_expert_recording(), "union", stages=None)
    assert target.window == (0.0, 120.0)
    assert target.events[["start", "end"]].to_numpy().tolist() == [
        [10.0, 11.5],
        [50.0, 51.0],
        [70.0, 71.0],
        [100.0, 101.0],
    ]
    assert target.raters == ("expert1", "expert2")


def test_intersection_gold_keeps_shared_samples_only():
    target = gold_standard(two_expert_recording(), "intersection", stages=None)
    assert target.events[["start", "end"]].to_numpy().tolist() == [[10.5, 11.0]]


def test_stage_restriction_excludes_and_counts_events():
    target = gold_standard(two_expert_recording(), "union", stages=(N2, N3))
    assert target.events["start"].tolist() == [10.0, 100.0]
    assert target.excluded == 2
    assert target.minutes == pytest.approx(1.0)


def test_single_rater_targets():
    recording = two_expert_recording(with_second=False)
    assert gold_standard(recording, "expert2") is None
    union = gold_standard(recording, "union", stages=None)
    assert union.events["start"].tolist() == [10.0, 50.0, 100.0]
    expert = gold_standard(two_expert_recording(), "expert2", stages=None)
    assert expert.window == (0.0, 300.0)
    assert len(expert.events) == 3
    with pytest.raises(ValueError):
        gold_standard(recording, "majority")


def test_score_detector_restricts_detections_to_the_target():
    recording = two_expert_recording()
    targets = gold_standards([recording], "union", stages=(N2, N3))
    detected = events((10.1, 11.1), (100.2, 101.0), (150, 151), (200, 201))
    frame = score_detector(targets, {"r1": detected})
    row = frame.iloc[0]
    assert (row["tp"], row["fp"], row["fn"]) == (2, 0, 0)
    assert row["detected_density"] == pytest.approx(2.0)
    assert "sample_kappa" in frame.columns
    many = score_many(targets, {"a": {"r1": detected}, "b": {"r1": events()}})
    assert many["detector"].tolist() == ["a", "b"]


def test_pairwise_agreement_is_symmetric_with_unit_diagonal():
    tables = {
        "a": events((0, 1), (5, 6)),
        "b": events((0.1, 1.1)),
        "c": events((20, 21)),
    }
    matrix = pairwise_agreement(tables)
    assert np.allclose(matrix.to_numpy(), matrix.to_numpy().T)
    assert (np.diag(matrix.to_numpy()) == 1).all()
    assert matrix.loc["a", "b"] == pytest.approx(2 / 3)
    assert matrix.loc["a", "c"] == 0.0
    pooled = pooled_pairwise_agreement({"r1": tables, "r2": tables})
    assert pooled.loc["a", "b"] == pytest.approx(2 / 3)


def test_sweep_and_leave_one_out_tuning(spindle_signal):
    signal, sf, truth = spindle_signal
    half = signal.size // 2
    recordings = []
    targets = {}
    for index, (start, stop) in enumerate([(0, half), (half, signal.size)]):
        recording = Recording(f"part{index}", signal[start:stop], sf, "C3")
        recording.annotations["expert1"] = truth.loc[
            (truth["start"] >= start / sf) & (truth["end"] <= stop / sf)
        ].assign(
            start=lambda f, s=start: f["start"] - s / sf, end=lambda f, s=start: f["end"] - s / sf
        )
        recordings.append(recording)
        targets[recording.id] = gold_standard(recording, "expert1", stages=None)
    counts = sweep_counts(RMSDetector(), recordings, targets, factors=(0.5, 1.0, 3.0), stages=None)
    assert set(counts["factor"]) == {0.5, 1.0, 3.0}
    curve = pooled_curve(counts)
    assert curve.set_index("factor").loc[1.0, "f1"] > curve.set_index("factor").loc[3.0, "f1"]
    loo = leave_one_out(counts)
    assert len(loo) == 2
    assert (loo["f1_oracle"] >= loo["f1_tuned"] - 1e-12).all()


def test_best_parameter_breaks_ties_towards_the_default():
    curve = pd.DataFrame({"factor": [0.8, 1.0, 1.2, 1.4], "f1": [0.5, 0.6, 0.6, 0.6]})
    assert best_parameter(curve) == 1.0
    assert best_parameter(curve, default=1.5) == 1.4


requires_dreams = pytest.mark.skipif(
    not (dreams.default_root() / "excerpt1.txt").exists(), reason="DREAMS data not downloaded"
)


@pytest.mark.data
@requires_dreams
def test_dreams_gold_standard_and_human_ceiling():
    recordings = dreams.load_all()
    union = gold_standards(recordings, "union")
    assert sum(len(target.events) for target in union.values()) == 355
    assert union["excerpt4"].excluded == 36
    expert1 = gold_standards(recordings, "expert1")
    second = {r.id: r.annotations["expert2"] for r in recordings if "expert2" in r.annotations}
    pooled = pool(score_detector(expert1, second, by_sample=False))
    assert pooled["f1"].iloc[0] == pytest.approx(0.70, abs=0.01)
