import numpy as np
import pandas as pd
import pytest

from spindlebench.ml import make_model
from spindlebench.recording import Recording
from spindlebench.vision.experiment import flat, recording_windows
from spindlebench.vision.render import Display, render_many

torch = pytest.importorskip("torch")
nets = pytest.importorskip("spindlebench.vision.nets")
display = pytest.importorskip("spindlebench.vision.display")

SF = 100.0


def make_recording(name, seed):
    rng = np.random.default_rng(seed)
    return Recording(name, rng.normal(0.0, 20.0, round(30 * SF)), SF, "C3")


def candidate_frame(names=("a", "b"), per=4):
    rows = []
    for name in names:
        start = 4.0 + 5.0 * np.arange(per)
        rows.append(
            pd.DataFrame(
                {
                    "recording": name,
                    "start": start,
                    "end": start + 0.8,
                    "label": np.arange(per) % 2,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def fold_models(frame, windows, make):
    models = {}
    x = flat(windows)
    for held_out in pd.unique(frame["recording"]):
        train = (frame["recording"] != held_out).to_numpy()
        models[held_out] = make().fit(x[train], frame["label"].to_numpy()[train])
    return models


def signal_net():
    return nets.WindowNet("signal", epochs=1, batch_size=4)


def test_signal_probabilities_match_each_recordings_model():
    frame = candidate_frame()
    windows = recording_windows([make_recording("a", 1), make_recording("b", 2)], frame, 3.0)
    models = fold_models(frame, windows, signal_net)
    out = display.signal_probabilities(windows, frame, models, gain=1.0)
    assert out.shape == (len(frame),)
    assert np.all(np.isfinite(out))
    for name, model in models.items():
        rows = (frame["recording"] == name).to_numpy()
        expected = model.predict_proba(flat(windows)[rows], display=Display(gain=1.0))[:, 1]
        assert np.allclose(out[rows], expected)


def test_signal_probabilities_depend_on_gain():
    frame = candidate_frame()
    windows = recording_windows([make_recording("a", 1), make_recording("b", 2)], frame, 3.0)
    models = fold_models(frame, windows, signal_net)
    low = display.signal_probabilities(windows, frame, models, gain=0.5)
    high = display.signal_probabilities(windows, frame, models, gain=2.0)
    assert not np.allclose(low, high)


def test_image_probabilities_match_each_recordings_model():
    frame = candidate_frame()
    windows = recording_windows([make_recording("a", 1), make_recording("b", 2)], frame, 3.0)
    backbone = nets.resnet_backbone(pretrained=False)
    features = nets.embed(render_many(windows, Display()), backbone)
    x = pd.DataFrame(features, columns=[f"emb_{i}" for i in range(features.shape[1])])
    models = {}
    for held_out in ("a", "b"):
        train = (frame["recording"] != held_out).to_numpy()
        models[held_out] = make_model("logistic").fit(x[train], frame["label"].to_numpy()[train])
    out = display.image_probabilities(windows, frame, models, backbone, gain=1.0)
    assert out.shape == (len(frame),)
    assert np.all(np.isfinite(out))
    for name, model in models.items():
        rows = (frame["recording"] == name).to_numpy()
        assert np.allclose(out[rows], model.predict_proba(x[rows])[:, 1])


def sweep_frame(keep, reference_keep, label):
    n = len(keep)
    return pd.DataFrame(
        {
            "model": "m",
            "gain": 1.0,
            "length": 5.0,
            "keep": keep,
            "reference_keep": reference_keep,
            "label": label,
            "recording": "r0",
        },
        index=range(n),
    )


def test_flip_summary_reference_display_has_zero_flip_rate():
    keep = [True, False, True, False]
    sweep = sweep_frame(keep, keep, [1, 0, 0, 1])
    out = display.flip_summary(sweep, {})
    assert out.loc[0, "flip_rate"] == 0.0
    assert out.loc[0, "kept"] == 2


def test_flip_summary_counts_changed_decisions_and_kept():
    sweep = sweep_frame([True, True, True, False], [True, False, False, False], [1, 1, 0, 0])
    out = display.flip_summary(sweep, {})
    assert out.loc[0, "flip_rate"] == pytest.approx(0.5)
    assert out.loc[0, "kept"] == 3
    assert out.loc[0, "f1"] == pytest.approx(4 / 5)


def test_flip_summary_missed_events_lower_f1():
    sweep = sweep_frame([True, False], [True, False], [1, 0])
    assert display.flip_summary(sweep, {"r0": 1, "r1": 2}).loc[0, "f1"] == pytest.approx(2 / 5)


def test_flip_summary_one_row_per_model_gain_and_length():
    first = sweep_frame([True, False], [True, False], [1, 0])
    second = first.assign(gain=2.0, length=3.0)
    other = first.assign(model="n")
    out = display.flip_summary(pd.concat([first, second, other], ignore_index=True), {})
    assert out[["model", "gain", "length"]].values.tolist() == [
        ["m", 1.0, 5.0],
        ["m", 2.0, 3.0],
        ["n", 1.0, 5.0],
    ]


def test_display_sweep_covers_every_candidate_gain_and_length():
    recordings = [make_recording("a", 1), make_recording("b", 2)]
    frame = candidate_frame()
    windows = recording_windows(recordings, frame, 3.0)
    models = {"net": fold_models(frame, windows, signal_net)}
    threshold = np.where(frame["recording"] == "a", 0.4, 0.6)
    predictions = {"net": frame.assign(threshold=threshold, keep=frame["label"] == 1)}
    gains, lengths = (1.0, 2.0), (2.0, 3.0)
    out = display.display_sweep(recordings, predictions, models, {}, gains, lengths)
    assert len(out) == len(frame) * 2 * 2
    assert set(out["gain"]) == set(gains)
    assert set(out["length"]) == set(lengths)
    assert (out["model"] == "net").all()
    assert not out["probability"].isna().any()
    assert np.array_equal(out["keep"], out["probability"] >= out["threshold"])
    first = out[(out["gain"] == 1.0) & (out["length"] == 2.0)]
    assert np.array_equal(first["threshold"], threshold)
    assert np.array_equal(first["reference_keep"], predictions["net"]["keep"])
    assert first[["recording", "start", "end", "label"]].equals(
        frame[["recording", "start", "end", "label"]]
    )
