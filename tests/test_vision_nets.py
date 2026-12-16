import numpy as np
import pytest
from sklearn.base import clone

from spindlebench.vision.render import BROAD_SPAN, SIGMA_SPAN, Display

torch = pytest.importorskip("torch")
nets = pytest.importorskip("spindlebench.vision.nets")

L = 100


def windows(n=12, seed=0, length=L):
    rng = np.random.default_rng(seed)
    out = np.zeros((n, 3, length), dtype=np.float32)
    out[:, 0] = rng.normal(0.0, 30.0, (n, length))
    out[:, 1] = rng.normal(0.0, 10.0, (n, length))
    out[:, 2, length // 3 : 2 * length // 3] = 1.0
    return out


def labelled(n=12):
    x = windows(n)
    y = np.arange(n) % 2
    x[y == 1, 1] *= 4.0
    return x.reshape(n, -1), y


def test_small_cnn_1d_returns_one_logit_per_window():
    net = nets.SmallCNN(1).eval()
    assert net(torch.zeros(5, 3, L)).shape == (5,)


def test_small_cnn_2d_returns_one_logit_per_image():
    net = nets.SmallCNN(2).eval()
    assert net(torch.zeros(4, 1, 32, 32)).shape == (4,)


def test_scaled_signal_divides_channels_by_their_spans():
    x = np.zeros((1, 3, 4), dtype=np.float32)
    x[0, 0] = [10.0, -20.0, 0.0, 5.0]
    x[0, 1] = [4.0, -8.0, 0.0, 2.0]
    out = nets.scaled_signal(x)
    assert np.allclose(out[0, 0], x[0, 0] / BROAD_SPAN)
    assert np.allclose(out[0, 1], x[0, 1] / SIGMA_SPAN)


def test_scaled_signal_clips_to_unit_range():
    x = np.full((1, 3, 3), 1000.0, dtype=np.float32)
    x[0, 1] = -1000.0
    out = nets.scaled_signal(x)
    assert np.all(out[0, 0] == 1.0)
    assert np.all(out[0, 1] == -1.0)


def test_scaled_signal_leaves_candidate_channel_unchanged():
    x = windows(3)
    assert np.array_equal(nets.scaled_signal(x, gain=2.0)[:, 2], x[:, 2])


def test_scaled_signal_gain_applies_before_clipping():
    x = np.zeros((1, 3, 2), dtype=np.float32)
    x[0, 0] = [BROAD_SPAN * 0.4, BROAD_SPAN * 0.8]
    out = nets.scaled_signal(x, gain=2.0)
    assert np.allclose(out[0, 0], [0.8, 1.0])


def test_scaled_signal_does_not_modify_input():
    x = windows(2)
    before = x.copy()
    nets.scaled_signal(x, gain=3.0)
    assert np.array_equal(x, before)


def test_augment_keeps_shape_and_dtype():
    x = windows(6)
    out = nets.augment(x, np.random.default_rng(0))
    assert out.shape == x.shape
    assert out.dtype == x.dtype


def test_augment_keeps_candidate_channel_binary():
    out = nets.augment(windows(8), np.random.default_rng(1))
    assert set(np.unique(out[:, 2])) <= {0.0, 1.0}


def test_augment_shifts_content_in_time():
    x = windows(8)
    out = nets.augment(x, np.random.default_rng(0))
    assert not np.array_equal(out[:, 2], x[:, 2])
    assert np.any(np.abs(out[:, 2].argmax(axis=1) - x[:, 2].argmax(axis=1)) > 0)
    assert np.all(np.abs(out[:, 2].argmax(axis=1) - x[:, 2].argmax(axis=1)) <= nets.SHIFT)


def test_augment_scales_traces_within_gain_range():
    x = np.zeros((6, 3, L), dtype=np.float32)
    x[:, 0, 40:60] = 1.0
    out = nets.augment(x, np.random.default_rng(3))
    peak = out[:, 0].max(axis=1)
    assert np.all(peak >= nets.GAIN_RANGE[0] - 1e-6)
    assert np.all(peak <= nets.GAIN_RANGE[1] + 1e-6)


def test_augment_does_not_modify_input():
    x = windows(6)
    before = x.copy()
    nets.augment(x, np.random.default_rng(0))
    assert np.array_equal(x, before)


def test_window_net_signal_predicts_row_stochastic_probabilities():
    x, y = labelled()
    proba = nets.WindowNet("signal", epochs=2, batch_size=4).fit(x, y).predict_proba(x)
    assert proba.shape == (len(x), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.all((proba >= 0.0) & (proba <= 1.0))


def test_window_net_image_predicts_row_stochastic_probabilities():
    x, y = labelled()
    net = nets.WindowNet("image", epochs=1, batch_size=4, display=Display(size=32, thickness=1))
    proba = net.fit(x, y).predict_proba(x)
    assert proba.shape == (len(x), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_window_net_same_seed_gives_identical_probabilities():
    x, y = labelled()
    first = nets.WindowNet("signal", seed=3, epochs=2, batch_size=4).fit(x, y).predict_proba(x)
    second = nets.WindowNet("signal", seed=3, epochs=2, batch_size=4).fit(x, y).predict_proba(x)
    assert np.array_equal(first, second)


def test_window_net_different_seeds_differ():
    x, y = labelled()
    first = nets.WindowNet("signal", seed=1, epochs=2, batch_size=4).fit(x, y).predict_proba(x)
    second = nets.WindowNet("signal", seed=2, epochs=2, batch_size=4).fit(x, y).predict_proba(x)
    assert not np.array_equal(first, second)


def test_window_net_predict_returns_binary_labels():
    x, y = labelled()
    labels = nets.WindowNet("signal", epochs=1, batch_size=4).fit(x, y).predict(x)
    assert labels.shape == (len(x),)
    assert set(np.unique(labels)) <= {0, 1}


def test_window_net_clone_keeps_parameters_and_is_unfitted():
    net = nets.WindowNet("image", seed=5, epochs=1, display=Display(size=32))
    copy = clone(net)
    assert copy.get_params()["seed"] == 5
    assert copy.get_params()["kind"] == "image"
    assert copy.display == Display(size=32)
    assert not hasattr(copy, "net_")


def test_cloned_window_net_fits():
    x, y = labelled()
    proba = clone(nets.WindowNet("signal", epochs=1, batch_size=4)).fit(x, y).predict_proba(x)
    assert proba.shape == (len(x), 2)


def test_window_net_unknown_kind_raises():
    x, y = labelled()
    with pytest.raises(ValueError, match="unknown kind"):
        nets.WindowNet("audio", epochs=1).fit(x, y)


def test_embed_with_random_resnet_returns_512_features():
    images = np.random.default_rng(0).random((2, 64, 64)).astype(np.float32)
    out = nets.embed(images, nets.resnet_backbone(pretrained=False))
    assert out.shape == (2, 512)
    assert np.all(np.isfinite(out))


def test_imagenet_batch_gives_colour_layout_for_grey_and_colour_images():
    rng = np.random.default_rng(0)
    grey = nets.imagenet_batch(rng.random((3, 16, 16)))
    colour = nets.imagenet_batch(rng.random((3, 3, 16, 16)))
    assert grey.shape == (3, 3, 16, 16)
    assert colour.shape == (3, 3, 16, 16)


def test_imagenet_batch_grey_equals_the_same_image_repeated_over_channels():
    grey = np.random.default_rng(1).random((2, 16, 16)).astype(np.float32)
    colour = np.repeat(grey[:, None], 3, axis=1)
    assert torch.equal(nets.imagenet_batch(grey), nets.imagenet_batch(colour))


def test_imagenet_batch_normalises_each_colour_channel_separately():
    images = np.zeros((1, 3, 4, 4), dtype=np.float32)
    out = nets.imagenet_batch(images)
    expected = -torch.tensor(nets.IMAGENET_MEAN) / torch.tensor(nets.IMAGENET_STD)
    assert torch.allclose(out[0, :, 0, 0], expected)
    assert not torch.allclose(out[0, 0], out[0, 2])


def test_embed_accepts_colour_images():
    images = np.random.default_rng(0).random((2, 3, 64, 64)).astype(np.float32)
    out = nets.embed(images, nets.resnet_backbone(pretrained=False))
    assert out.shape == (2, 512)
    assert np.all(np.isfinite(out))
