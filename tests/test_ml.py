import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from spindlebench.datasets import dreams
from spindlebench.detectors import PRIMARY, get_detector
from spindlebench.evaluation import gold_standards, match_events, pool, score_detector
from spindlebench.events import empty_events, make_events
from spindlebench.ml import (
    ABSOLUTE_FEATURES,
    SIGNAL_FEATURES,
    FilteredDetector,
    best_threshold,
    build_candidates,
    build_dataset,
    candidate_features,
    cross_validate,
    detector_candidates,
    f1_curve,
    feature_columns,
    feature_importance,
    kept_events,
    label_candidates,
    logistic_coefficients,
    make_model,
    out_of_fold,
    overlap_votes,
    overlaps_any,
    recording_candidates,
    run_detectors,
    truth_target,
)
from spindlebench.recording import Recording
from spindlebench.simulation.scenarios import SimulationConfig, simulate
from spindlebench.staging import N2, WAKE, Hypnogram


def events(*pairs):
    return make_events([a for a, _ in pairs], [b for _, b in pairs])


def test_build_candidates_merges_overlaps_and_records_votes():
    detections = {
        "a": events((1.0, 2.0), (10.0, 11.0)),
        "b": events((1.2, 2.4)),
        "c": events((20.0, 20.5)),
    }
    candidates = build_candidates(detections)
    assert candidates["n_votes"].tolist() == [2, 1, 1]
    assert candidates[["vote_a", "vote_b", "vote_c"]].to_numpy().tolist() == [
        [1, 1, 0],
        [1, 0, 0],
        [0, 0, 1],
    ]
    first = candidates.iloc[0]
    assert first["start"] == pytest.approx(1.1)
    assert first["end"] == pytest.approx(2.2)
    assert (first["union_start"], first["union_end"]) == (1.0, 2.4)


def test_build_candidates_keeps_touching_events_apart():
    candidates = build_candidates({"a": events((1.0, 2.0)), "b": events((2.0, 3.0))})
    assert len(candidates) == 2
    assert candidates["n_votes"].tolist() == [1, 1]


def test_build_candidates_counts_each_detector_once_in_a_chain():
    detections = {"a": events((1.0, 2.0), (2.5, 3.5)), "b": events((1.8, 2.7))}
    candidates = build_candidates(detections)
    assert len(candidates) == 1
    assert candidates[["vote_a", "vote_b", "n_votes"]].iloc[0].tolist() == [1, 1, 2]
    assert candidates["start"].iloc[0] == pytest.approx(1.8)


def test_build_candidates_without_detections_has_every_column():
    candidates = build_candidates({"a": empty_events(), "b": empty_events()})
    assert len(candidates) == 0
    assert {"vote_a", "vote_b", "n_votes", "union_start", "union_end"} <= set(candidates.columns)


def test_overlaps_any_agrees_with_brute_force():
    rng = np.random.default_rng(3)
    starts = rng.uniform(0, 100, 60)
    some = make_events(starts, starts + rng.uniform(0.1, 3.0, 60))
    starts = rng.uniform(0, 100, 40)
    others = make_events(starts, starts + rng.uniform(0.1, 5.0, 40))
    brute = [
        bool(np.any((others["start"] < row.end) & (others["end"] > row.start)))
        for row in some.itertuples()
    ]
    assert overlaps_any(some, others).tolist() == brute
    assert overlaps_any(some, empty_events()).sum() == 0


def test_detector_candidates_keep_the_base_events_with_votes():
    detections = {"a": events((1.0, 2.0), (5.0, 6.0)), "b": events((1.5, 1.7)), "c": empty_events()}
    candidates = detector_candidates(detections, "a")
    assert candidates[["start", "end"]].to_numpy().tolist() == [[1.0, 2.0], [5.0, 6.0]]
    assert candidates["vote_a"].tolist() == [1, 1]
    assert candidates["vote_b"].tolist() == [1, 0]
    assert candidates["vote_c"].tolist() == [0, 0]
    assert candidates["n_votes"].tolist() == [2, 1]
    assert overlap_votes(events((0.0, 0.5)), detections)["n_votes"].tolist() == [0]


def test_label_candidates_follow_warby_matching():
    gold = events((1.0, 2.0), (8.0, 9.0))
    candidates = events((1.1, 2.0), (5.0, 6.0), (7.0, 12.0))
    assert label_candidates(candidates, gold).tolist() == [1, 0, 0]
    assert label_candidates(events((8.0, 9.2)), gold).tolist() == [1]


def test_feature_columns_drop_microvolt_features_and_append_votes():
    assert feature_columns() == list(SIGNAL_FEATURES)
    scale_free = feature_columns(scale_free=True)
    assert not set(ABSOLUTE_FEATURES) & set(scale_free)
    assert feature_columns(["a", "b"])[-3:] == ["vote_a", "vote_b", "n_votes"]


def test_truth_target_keeps_only_events_in_the_requested_stages():
    recording = Recording(
        "r",
        np.zeros(6000),
        100.0,
        "Cz",
        hypnogram=Hypnogram(np.array([N2, WAKE], dtype=object), 30.0),
        annotations={"truth": events((10.0, 11.0), (40.0, 41.0))},
    )
    target = truth_target(recording)
    assert target.events[["start", "end"]].to_numpy().tolist() == [[10.0, 11.0]]
    assert target.excluded == 1
    assert target.minutes == pytest.approx(0.5)


@pytest.fixture(scope="module")
def labelled(spindle_signal):
    signal, sf, truth = spindle_signal
    recording = Recording("syn", signal, sf, "C3", annotations={"truth": truth})
    rng = np.random.default_rng(11)
    starts = rng.choice(np.arange(0.0, 290.0, 3.0), 40, replace=False) + rng.uniform(0, 0.5, 40)
    false = make_events(starts, starts + rng.uniform(0.6, 1.5, 40))
    false = false.loc[~overlaps_any(false, truth)]
    proposed = pd.concat([truth.iloc[2:], false], ignore_index=True)
    detections = {"x": make_events(proposed["start"] + 0.05, proposed["end"] - 0.05)}
    frame, missed = recording_candidates(recording, detections, truth_target(recording))
    return frame, missed, len(truth), len(false)


def test_recording_candidates_label_every_candidate_and_count_misses(labelled):
    frame, missed, n_truth, n_false = labelled
    assert len(frame) == n_truth - 2 + n_false
    assert frame["label"].sum() == n_truth - 2
    assert missed == 2
    assert set(feature_columns(["x"])) <= set(frame.columns)
    assert (frame["recording"] == "syn").all()


@pytest.mark.parametrize(
    "feature", ["background_ratio", "rel_sigma", "a7_sigma_corr", "a7_rel_sigma_power"]
)
def test_spindle_candidates_stand_out_on_sigma_features(labelled, feature):
    frame = labelled[0]
    assert roc_auc_score(frame["label"], frame[feature]) > 0.9


def test_candidate_features_of_no_candidates_have_feature_columns(spindle_signal):
    signal, sf, _ = spindle_signal
    frame = candidate_features(
        build_candidates({"x": empty_events()}), signal, sf, np.ones(signal.size, bool)
    )
    assert len(frame) == 0
    assert set(SIGNAL_FEATURES) <= set(frame.columns)


def test_candidate_features_without_a7_baseline_leave_a7_features_missing(spindle_signal):
    signal, sf, truth = spindle_signal
    frame = candidate_features(truth.iloc[:3], signal, sf, np.zeros(signal.size, bool))
    assert frame["a7_sigma_corr"].isna().all()
    assert frame["frequency"].notna().all()


def test_build_dataset_skips_recordings_without_targets(spindle_signal):
    signal, sf, truth = spindle_signal
    whole = Recording("syn", signal, sf, "C3", annotations={"truth": truth})
    halves = [whole.segment(0, 150), whole.segment(150, 300)]
    halves = [
        Recording(f"half{i}", h.signal, sf, "C3", annotations=h.annotations)
        for i, h in enumerate(halves)
    ]
    detections = {h.id: {"x": h.annotations["truth"].iloc[1:]} for h in halves}
    targets = {"half0": truth_target(halves[0])}
    frame, missed = build_dataset(halves, detections, targets)
    assert set(frame["recording"]) == {"half0"}
    assert missed == {"half0": 1}
    unlabelled, _ = build_dataset(halves, detections)
    assert "label" not in unlabelled.columns
    assert set(unlabelled["recording"]) == {"half0", "half1"}


def test_f1_curve_counts_unproposed_gold_events_as_misses():
    probability = np.array([0.9, 0.8, 0.3, 0.2])
    label = np.array([1, 1, 0, 1])
    curve = f1_curve(probability, label, thresholds=[0.1, 0.25, 0.5, 0.85]).set_index("threshold")
    assert curve["f1"].tolist() == pytest.approx([6 / 7, 4 / 6, 4 / 5, 2 / 4])
    with_missed = f1_curve(probability, label, missed=10, thresholds=[0.5]).iloc[0]
    assert with_missed["fn"] == 11
    assert with_missed["f1"] == pytest.approx(4 / 15)
    assert best_threshold(probability, label) == pytest.approx(0.11)


def separable(n_recordings=4, n=120, seed=0, inverted=()):
    rng = np.random.default_rng(seed)
    frames = []
    for r in range(n_recordings):
        label = rng.integers(0, 2, n)
        signal = (1 - 2 * label if f"r{r}" in inverted else 2 * label - 1) + rng.normal(0, 0.5, n)
        frames.append(
            pd.DataFrame(
                {
                    "recording": f"r{r}",
                    "start": np.arange(n) * 5.0,
                    "end": np.arange(n) * 5.0 + 1.0,
                    "label": label,
                    "x1": signal,
                    "x2": rng.normal(size=n),
                    "x3": rng.normal(size=n),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("model", ["logistic", "forest", "boosting"])
def test_cross_validate_predicts_every_candidate_from_other_recordings(model):
    frame = separable(n_recordings=3, n=100)
    predictions = cross_validate(frame, ["x1", "x2", "x3"], model)
    assert predictions["probability"].notna().all()
    assert predictions.groupby("recording")["threshold"].nunique().eq(1).all()
    assert (predictions["keep"] == (predictions["probability"] >= predictions["threshold"])).all()
    assert roc_auc_score(predictions["label"], predictions["probability"]) > 0.9


def test_cross_validate_never_sees_the_held_out_labels():
    frame = separable(inverted=("r3",))
    predictions = cross_validate(frame, ["x1", "x2", "x3"], "logistic")
    held = predictions.loc[predictions["recording"] == "r3"]
    assert roc_auc_score(held["label"], held["probability"]) < 0.1


def test_out_of_fold_needs_two_groups():
    frame = separable(n_recordings=1)
    with pytest.raises(ValueError, match="two groups"):
        out_of_fold(make_model("logistic"), frame[["x1"]], frame["label"], frame["recording"])


def test_make_model_rejects_unknown_names():
    with pytest.raises(ValueError, match="unknown model"):
        make_model("svm")


def test_kept_events_cover_every_requested_recording():
    predictions = pd.DataFrame(
        {
            "recording": ["a", "a", "b"],
            "start": [1.0, 5.0, 2.0],
            "end": [2.0, 6.0, 3.0],
            "probability": [0.9, 0.2, 0.4],
            "keep": [True, False, False],
        }
    )
    tables = kept_events(predictions, ["a", "b", "c"])
    assert tables["a"][["start", "end", "probability"]].to_numpy().tolist() == [[1.0, 2.0, 0.9]]
    assert len(tables["b"]) == 0
    assert len(tables["c"]) == 0


def test_feature_importance_and_coefficients_find_the_informative_feature():
    frame = separable()
    importance = feature_importance(frame, ["x1", "x2", "x3"], "forest", n_repeats=3)
    assert importance["feature"].iloc[0] == "x1"
    coefficients = logistic_coefficients(frame, ["x1", "x2", "x3"])
    assert coefficients.index[0] == "x1"
    assert coefficients["x1"] > 0


@pytest.fixture(scope="module")
def simulated():
    names = ("rms", "dual_threshold", "a7")
    detectors = {name: get_detector(name) for name in names}
    recordings = [simulate(SimulationConfig(duration=300), seed=seed) for seed in range(4)]
    detections = {r.id: run_detectors(detectors, r) for r in recordings}
    targets = {r.id: truth_target(r) for r in recordings}
    return names, recordings, detections, targets


def test_filtered_detector_trains_and_filters_a_new_recording(simulated):
    names, recordings, detections, targets = simulated
    frame, missed = build_dataset(recordings[:3], detections, targets)
    assert 0 < frame["label"].mean() < 1
    detector = FilteredDetector.train(
        frame, feature_columns(names), "logistic", missed, detectors=names
    )
    assert 0.0 < detector.threshold < 1.0
    test = recordings[3]
    kept = detector.detect_recording(test)
    assert (kept["probability"] >= detector.threshold).all()
    union = build_candidates(detections[test.id])
    assert len(kept) <= len(union)
    assert match_events(targets[test.id].events, kept).f1 > 0.5
    precomputed = detector.apply(test, detections[test.id])
    assert precomputed[["start", "end"]].equals(kept[["start", "end"]])


def test_filtered_detector_on_one_base_detector(simulated):
    names, recordings, detections, targets = simulated
    frame, missed = build_dataset(recordings[:3], detections, targets, base="a7")
    detector = FilteredDetector.train(
        frame, feature_columns(names), "logistic", missed, detectors=names, base="a7"
    )
    kept = detector.apply(recordings[3], detections[recordings[3].id])
    a7 = detections[recordings[3].id]["a7"]
    assert set(map(tuple, kept[["start", "end"]].to_numpy())) <= set(
        map(tuple, a7[["start", "end"]].to_numpy())
    )


def test_filtered_detector_requires_a_model(spindle_signal):
    signal, sf, _ = spindle_signal
    with pytest.raises(ValueError, match="no fitted model"):
        FilteredDetector(detectors=("rms",)).detect(signal, sf)


def test_filtered_detector_refuses_single_class_training():
    frame = separable()
    frame["label"] = 1
    with pytest.raises(ValueError, match="both"):
        FilteredDetector.train(frame, ["x1"], "logistic")


requires_dreams = pytest.mark.skipif(
    not (dreams.default_root() / "excerpt1.txt").exists(), reason="DREAMS data not downloaded"
)


@pytest.mark.data
@requires_dreams
def test_dreams_filtered_union_beats_every_single_detector():
    recordings = dreams.load_all()
    targets = gold_standards(recordings, "union")
    detectors = {name: get_detector(name) for name in PRIMARY}
    detections = {r.id: run_detectors(detectors, r) for r in recordings}
    frame, missed = build_dataset(recordings, detections, targets)
    n_gold = sum(len(target.events) for target in targets.values())
    assert sum(missed.values()) / n_gold < 0.25
    predictions = cross_validate(frame, feature_columns(PRIMARY), "logistic", missed)
    filtered = pool(score_detector(targets, kept_events(predictions, targets), by_sample=False))
    singles = [
        pool(score_detector(targets, {i: d[name] for i, d in detections.items()}, by_sample=False))
        for name in PRIMARY
    ]
    assert filtered["f1"].iloc[0] > max(s["f1"].iloc[0] for s in singles) + 0.05
