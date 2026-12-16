import numpy as np
import pandas as pd
import pytest

from spindlebench.evaluation import score_detector
from spindlebench.evaluation.gold import EvaluationTarget
from spindlebench.events import make_events
from spindlebench.ml import cross_validate, make_model
from spindlebench.recording import Recording
from spindlebench.vision.experiment import (
    cross_validate_estimator,
    flat,
    leaderboard,
    recording_windows,
)
from spindlebench.vision.windows import candidate_windows, traces

SF = 100.0
FEATURES = ["signal", "noise"]


def synthetic_frame(n_recordings=4, per=12, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_recordings):
        label = np.arange(per) % 2
        start = np.arange(per) * 1.0
        rows.append(
            pd.DataFrame(
                {
                    "recording": f"r{r}",
                    "start": start,
                    "end": start + 0.5,
                    "label": label,
                    "signal": label * 2.0 + rng.normal(0.0, 0.7, per),
                    "noise": rng.normal(0.0, 1.0, per),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def make_recording(name, sf=SF, seconds=12, seed=0):
    rng = np.random.default_rng(seed)
    return Recording(name, rng.normal(0.0, 20.0, round(seconds * sf)), sf, "C3")


def interleaved_candidates():
    return pd.DataFrame(
        {
            "recording": ["b", "a", "b", "a", "a", "b"],
            "start": [2.0, 3.0, 5.0, 6.0, 8.0, 9.0],
            "end": [2.5, 4.0, 6.0, 6.4, 8.5, 9.8],
        },
        index=[10, 11, 12, 13, 14, 15],
    )


def test_cross_validate_estimator_matches_ml_cross_validate():
    frame = synthetic_frame()
    expected = cross_validate(frame, FEATURES, "logistic")
    out, _ = cross_validate_estimator(frame, frame[FEATURES], make_model("logistic"))
    assert np.allclose(out["probability"], expected["probability"])
    assert np.allclose(out["threshold"], expected["threshold"])
    assert np.array_equal(out["keep"], expected["keep"])


def test_cross_validate_estimator_matches_with_missed_events():
    frame = synthetic_frame()
    missed = {"r0": 3, "r2": 5}
    expected = cross_validate(frame, FEATURES, "logistic", missed=missed)
    out, _ = cross_validate_estimator(frame, frame[FEATURES], make_model("logistic"), missed=missed)
    assert np.allclose(out["threshold"], expected["threshold"])
    assert np.array_equal(out["keep"], expected["keep"])


def test_cross_validate_estimator_returns_one_fitted_model_per_recording():
    frame = synthetic_frame()
    _, models = cross_validate_estimator(frame, frame[FEATURES], make_model("logistic"))
    assert set(models) == {"r0", "r1", "r2", "r3"}
    for model in models.values():
        assert model.predict_proba(frame[FEATURES]).shape == (len(frame), 2)


def test_cross_validate_estimator_output_columns_and_order():
    frame = synthetic_frame()
    out, _ = cross_validate_estimator(frame, frame[FEATURES], make_model("logistic"))
    assert list(out.columns) == [
        "recording",
        "start",
        "end",
        "label",
        "probability",
        "threshold",
        "keep",
    ]
    assert out["recording"].tolist() == frame["recording"].tolist()
    assert not out["probability"].isna().any()


def test_thresholds_are_constant_within_each_recording():
    frame = synthetic_frame()
    out, _ = cross_validate_estimator(frame, frame[FEATURES], make_model("logistic"))
    assert (out.groupby("recording")["threshold"].nunique() == 1).all()


def test_held_out_model_never_saw_its_recording():
    frame = synthetic_frame()
    out, models = cross_validate_estimator(frame, frame[FEATURES], make_model("logistic"))
    for name, model in models.items():
        rows = frame["recording"] == name
        refit = model.predict_proba(frame.loc[rows, FEATURES])[:, 1]
        assert np.allclose(out.loc[rows, "probability"], refit)


def test_flat_has_one_row_per_window_and_three_columns_per_sample():
    windows = np.random.default_rng(0).random((5, 3, 40)).astype(np.float32)
    out = flat(windows)
    assert isinstance(out, pd.DataFrame)
    assert out.shape == (5, 120)
    assert np.array_equal(out.to_numpy()[2], windows[2].ravel())


def test_recording_windows_follow_candidate_row_order():
    recordings = [make_recording("a", seed=1), make_recording("b", seed=2)]
    candidates = interleaved_candidates()
    out = recording_windows(recordings, candidates, length=2.0)
    assert out.shape == (6, 3, 200)
    for rid, recording in zip("ab", recordings, strict=True):
        rows = (candidates["recording"] == rid).to_numpy()
        expected = candidate_windows(
            candidates[rows], traces(recording.signal, recording.sf), recording.sf, 2.0
        )
        assert np.array_equal(out[rows], expected)


def test_recording_windows_candidate_channel_is_centred_on_each_row():
    recordings = [make_recording("a", seed=1), make_recording("b", seed=2)]
    candidates = interleaved_candidates()
    out = recording_windows(recordings, candidates, length=2.0)
    for i, row in enumerate(candidates.itertuples()):
        marked = np.flatnonzero(out[i, 2])
        assert marked.size == round((row.end - row.start) * SF)
        assert abs((marked.mean() + 0.5) / SF - 1.0) < 0.02


def test_recording_windows_use_the_right_recording_signal():
    recordings = [make_recording("a", seed=1), make_recording("b", seed=2)]
    candidates = interleaved_candidates()
    out = recording_windows(recordings, candidates, length=2.0)
    swapped = recording_windows(recordings[::-1], candidates, length=2.0)
    assert np.array_equal(out, swapped)
    only_a = candidates[candidates["recording"] == "a"]
    alone = recording_windows(recordings[:1], only_a, length=2.0)
    assert np.array_equal(out[(candidates["recording"] == "a").to_numpy()], alone)


def test_recording_windows_reject_mixed_sampling_rates():
    recordings = [make_recording("a"), make_recording("b", sf=200.0)]
    with pytest.raises(ValueError, match="sampling rate"):
        recording_windows(recordings, interleaved_candidates(), length=2.0)


def make_target(name, gold):
    n = round(60 * SF)
    return EvaluationTarget(
        recording_id=name,
        kind="union",
        events=make_events(*gold),
        mask=np.ones(n, dtype=bool),
        window=(0.0, 60.0),
        sf=SF,
        raters=("expert1",),
        excluded=0,
    )


def scored(detections):
    targets = {
        "a": make_target("a", ([5.0, 15.0, 25.0], [6.0, 16.0, 26.0])),
        "b": make_target("b", ([5.0, 15.0], [6.0, 16.0])),
    }
    tables = {name: make_events(*pair) for name, pair in detections.items()}
    return score_detector(targets, tables, by_sample=False)


def test_leaderboard_has_one_row_per_model_with_f1():
    perfect = scored({"a": ([5.0, 15.0, 25.0], [6.0, 16.0, 26.0]), "b": ([5.0, 15.0], [6.0, 16.0])})
    partial = scored({"a": ([5.0], [6.0]), "b": ([35.0], [36.0])})
    board = leaderboard({"perfect": perfect, "partial": partial})
    assert board["model"].tolist() == ["perfect", "partial"]
    assert list(board.columns) == [
        "model",
        "n_gold",
        "n_detected",
        "tp",
        "fp",
        "fn",
        "precision",
        "recall",
        "f1",
    ]
    assert board.loc[0, "f1"] == pytest.approx(1.0)
    assert board.loc[1, "f1"] < board.loc[0, "f1"]


def test_leaderboard_pools_counts_over_recordings():
    partial = scored({"a": ([5.0], [6.0]), "b": ([35.0], [36.0])})
    row = leaderboard({"partial": partial}).iloc[0]
    assert (row["n_gold"], row["n_detected"]) == (5, 2)
    assert (row["tp"], row["fp"], row["fn"]) == (1, 1, 4)
    assert row["f1"] == pytest.approx(2 / (2 + 1 + 4))
