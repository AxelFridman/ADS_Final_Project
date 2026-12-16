from spindlebench.vision.style import MODEL_COLORS, MODEL_LABELS, model_color, model_label
from spindlebench.viz.style import EXPERT_COLORS, detector_color, detector_label


def test_filter_keeps_the_colour_and_name_it_has_everywhere_else():
    for name in ("filter", "filter_no_votes"):
        assert model_color(name) == detector_color("filtered")
        assert model_label(name).startswith(detector_label("filtered"))
    assert model_color("human_expert2") == EXPERT_COLORS["expert2"]


def test_seeds_share_a_colour_and_keep_their_number_in_the_label():
    assert model_color("signal_cnn_s0") == model_color("signal_cnn_s2")
    assert model_label("signal_cnn_s2") == "1D CNN, seed 2"
    assert model_label("signal_cnn") == "1D CNN"


def test_every_model_family_has_both_and_distinct_families_differ():
    assert MODEL_COLORS.keys() == MODEL_LABELS.keys()
    families = ("filter", "image_pretrained", "image_random", "signal_cnn", "image_cnn")
    assert len({model_color(name) for name in families}) == len(families)
