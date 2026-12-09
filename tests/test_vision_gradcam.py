import numpy as np
import pytest

from spindlebench.ml import make_model
from spindlebench.vision.render import Display, candidate_columns, render_many

torch = pytest.importorskip("torch")
nets = pytest.importorskip("spindlebench.vision.nets")
gradcam = pytest.importorskip("spindlebench.vision.gradcam")

L = 100


def windows(n=6, seed=0):
    rng = np.random.default_rng(seed)
    out = np.zeros((n, 3, L), dtype=np.float32)
    out[:, 0] = rng.normal(0.0, 40.0, (n, L))
    out[:, 1] = rng.normal(0.0, 15.0, (n, L))
    out[:, 2, 40:60] = 1.0
    return out


def fitted_logistic(features, labels):
    return make_model("logistic").fit(features, labels)


def test_head_weights_equal_coef_over_scale():
    rng = np.random.default_rng(0)
    x = rng.normal(2.0, 3.0, (40, 512))
    y = np.arange(40) % 2
    model = fitted_logistic(x, y)
    expected = model[-1].coef_.ravel() / model[-2].scale_
    weights = gradcam.head_weights(model)
    assert weights.shape == (512,)
    assert np.allclose(weights, expected)


def test_head_weights_reproduce_the_logit_up_to_a_constant():
    rng = np.random.default_rng(1)
    x = rng.normal(0.0, 2.0, (40, 512))
    y = np.arange(40) % 2
    model = fitted_logistic(x, y)
    offset = model.decision_function(x) - x @ gradcam.head_weights(model)
    assert np.allclose(offset, offset[0])


def test_feature_maps_have_512_channels():
    maps = gradcam.feature_maps(nets.resnet_backbone(pretrained=False))
    with torch.no_grad():
        out = maps(torch.zeros(1, 3, 64, 64))
    assert out.shape[:2] == (1, 512)


def test_gradcam_maps_are_normalised_images():
    backbone = nets.resnet_backbone(pretrained=False)
    images = render_many(windows(6), Display())
    features = nets.embed(images, backbone)
    model = fitted_logistic(features, np.arange(6) % 2)
    cams = gradcam.gradcam(images[:3], backbone, model)
    assert cams.shape == (3, 224, 224)
    assert np.all(np.isfinite(cams))
    assert cams.min() >= 0.0
    assert cams.max() <= 1.0
    for cam in cams:
        assert cam.max() == pytest.approx(1.0) or cam.max() == 0.0


def test_gradcam_batches_give_the_same_maps():
    backbone = nets.resnet_backbone(pretrained=False)
    images = render_many(windows(6), Display(size=64))
    model = fitted_logistic(nets.embed(images, backbone), np.arange(6) % 2)
    whole = gradcam.gradcam(images[:3], backbone, model, batch_size=3)
    parts = gradcam.gradcam(images[:3], backbone, model, batch_size=1)
    assert np.allclose(whole, parts, atol=1e-5)


def test_gradcam_without_images_returns_empty_stack():
    backbone = nets.resnet_backbone(pretrained=False)
    images = render_many(windows(6), Display(size=64))
    model = fitted_logistic(nets.embed(images, backbone), np.arange(6) % 2)
    assert gradcam.gradcam(images[:0], backbone, model).shape[0] == 0


def test_evidence_regions_mass_in_top_half_is_broad_panel():
    cam = np.zeros((1, 20, 20))
    cam[0, :10] = 1.0
    out = gradcam.evidence_regions(cam, windows(1))
    assert out.loc[0, "broad_panel"] == pytest.approx(1.0)


def test_evidence_regions_mass_in_bottom_half_is_not_broad_panel():
    cam = np.zeros((1, 20, 20))
    cam[0, 10:] = 1.0
    out = gradcam.evidence_regions(cam, windows(1))
    assert out.loc[0, "broad_panel"] == pytest.approx(0.0)


def test_evidence_regions_mass_inside_candidate_columns():
    window = windows(1)
    inside = candidate_columns(window[0, 2], 20)
    cam = np.zeros((1, 20, 20))
    cam[0][:, inside] = 1.0
    out = gradcam.evidence_regions(cam, window)
    assert out.loc[0, "candidate_columns"] == pytest.approx(1.0)


def test_evidence_regions_mass_outside_candidate_columns():
    window = windows(1)
    inside = candidate_columns(window[0, 2], 20)
    cam = np.zeros((1, 20, 20))
    cam[0][:, ~inside] = 1.0
    out = gradcam.evidence_regions(cam, window)
    assert out.loc[0, "candidate_columns"] == pytest.approx(0.0)


def test_evidence_regions_candidate_width_is_the_shaded_share():
    out = gradcam.evidence_regions(np.ones((1, 20, 20)), windows(1))
    assert out.loc[0, "candidate_width"] == pytest.approx(0.2, abs=0.06)
    assert out.loc[0, "candidate_columns"] == pytest.approx(out.loc[0, "candidate_width"])


def test_evidence_regions_zero_map_gives_zero_shares():
    out = gradcam.evidence_regions(np.zeros((2, 20, 20)), windows(2))
    assert len(out) == 2
    assert (out["broad_panel"] == 0.0).all()
    assert (out["candidate_columns"] == 0.0).all()


def test_evidence_regions_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        gradcam.evidence_regions(np.ones((2, 20, 20)), windows(3))
