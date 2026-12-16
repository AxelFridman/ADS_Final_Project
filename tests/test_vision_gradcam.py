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


def grey_image(size=28, ink=((14, 14),)):
    image = np.ones((size, size), dtype=np.float32)
    for row, column in ink:
        image[row, column] = 0.0
    return image


def test_near_ink_marks_a_square_round_a_single_grey_ink_pixel():
    region = gradcam.near_ink(grey_image(), 3)
    assert region.sum() == 7 * 7
    assert region[11:18, 11:18].all()
    assert not region[10, 14]
    assert not region[14, 18]


def test_near_ink_on_colour_image_uses_only_the_two_trace_channels():
    image = np.ones((3, 28, 28), dtype=np.float32)
    image[2, 5, 5] = 0.0
    assert not gradcam.near_ink(image, 2).any()
    image[1, 20, 20] = 0.0
    region = gradcam.near_ink(image, 2)
    assert region.sum() == 5 * 5
    assert region[20, 20]


def test_evidence_regions_without_images_has_no_ink_columns():
    out = gradcam.evidence_regions(np.ones((1, 28, 28)), windows(1))
    assert "near_ink" not in out.columns
    assert "ink_area" not in out.columns


def test_evidence_regions_cam_on_the_ink_is_all_near_ink():
    image = grey_image()
    cam = (image == 0.0).astype(float)[None]
    out = gradcam.evidence_regions(cam, windows(1), images=image[None])
    assert out.loc[0, "near_ink"] == pytest.approx(1.0)
    assert out.loc[0, "ink_area"] < 0.1


def test_evidence_regions_flat_cam_near_ink_equals_ink_area():
    image = grey_image(ink=((6, 6), (20, 22)))
    out = gradcam.evidence_regions(np.ones((1, 28, 28)), windows(1), images=image[None])
    assert out.loc[0, "near_ink"] == pytest.approx(out.loc[0, "ink_area"])
    assert 0.0 < out.loc[0, "ink_area"] < 1.0


def test_evidence_regions_ink_radius_scales_with_image_size():
    image = grey_image(size=28)
    out = gradcam.evidence_regions(np.ones((1, 28, 28)), windows(1), images=image[None])
    assert out.loc[0, "ink_area"] == pytest.approx(25 / 28**2)


def head_model(seed=0, columns=1024):
    rng = np.random.default_rng(seed)
    x = rng.normal(1.0, 2.0, (40, columns))
    return fitted_logistic(x, np.arange(40) % 2)


def split_images(n=3, size=64):
    return render_many(windows(n), Display(size=size, layout="split"))


def test_raw_cams_keep_a_non_square_resolution():
    backbone = nets.resnet_backbone(False)
    images = np.random.default_rng(0).random((3, 32, 64)).astype(np.float32)
    weights = np.random.default_rng(1).normal(size=512)
    cams = gradcam.raw_cams(images, backbone, weights)
    assert cams.shape == (3, 32, 64)
    assert cams.min() >= 0.0


def test_raw_cams_are_not_normalised():
    backbone = nets.resnet_backbone(False)
    images = np.random.default_rng(0).random((2, 32, 64)).astype(np.float32)
    weights = np.random.default_rng(1).normal(size=512)
    small = gradcam.raw_cams(images, backbone, weights)
    large = gradcam.raw_cams(images, backbone, weights * 10.0)
    assert np.allclose(large, small * 10.0, rtol=1e-3, atol=1e-5)


def test_raw_cams_without_images_returns_empty_stack():
    backbone = nets.resnet_backbone(False)
    cams = gradcam.raw_cams(np.zeros((0, 32, 64), dtype=np.float32), backbone, np.ones(512))
    assert cams.shape == (0, 32, 64)


def test_normalise_divides_each_map_by_its_own_max():
    cams = np.zeros((3, 4, 4))
    cams[0, 1, 1] = 2.0
    cams[0, 2, 2] = 1.0
    cams[1, 0, 0] = 10.0
    out = gradcam.normalise(cams)
    assert out[0].max() == pytest.approx(1.0)
    assert out[0, 2, 2] == pytest.approx(0.5)
    assert out[1].max() == pytest.approx(1.0)


def test_normalise_keeps_zero_maps_at_zero():
    cams = np.zeros((2, 4, 4))
    cams[1, 0, 0] = 3.0
    out = gradcam.normalise(cams)
    assert np.all(out[0] == 0.0)
    assert np.all(np.isfinite(out))


def test_normalise_empty_stack_is_empty():
    assert gradcam.normalise(np.zeros((0, 4, 4))).shape == (0, 4, 4)


def test_split_gradcam_stacks_panels_into_normalised_maps():
    backbone = nets.resnet_backbone(False)
    images = split_images()
    cams = gradcam.split_gradcam(images, backbone, head_model())
    assert cams.shape == (3, 64, 64)
    assert np.all(np.isfinite(cams))
    assert cams.min() >= 0.0
    assert cams.max() <= 1.0
    for cam in cams:
        assert cam.max() == pytest.approx(1.0) or cam.max() == 0.0


def test_split_gradcam_top_half_is_the_first_weight_half_over_the_joint_peak():
    backbone = nets.resnet_backbone(False)
    images = split_images()
    model = head_model()
    weights = gradcam.head_weights(model)
    top = gradcam.raw_cams(images[:, 0], backbone, weights[:512])
    bottom = gradcam.raw_cams(images[:, 1], backbone, weights[512:])
    peak = np.maximum(top.reshape(3, -1).max(axis=1), bottom.reshape(3, -1).max(axis=1))
    cams = gradcam.split_gradcam(images, backbone, model)
    scale = np.maximum(peak, 1e-12)[:, None, None]
    assert np.allclose(cams[:, :32], top / scale, atol=1e-5)
    assert np.allclose(cams[:, 32:], bottom / scale, atol=1e-5)
