import matplotlib
import matplotlib.pyplot as plt

from spindlebench.viz import style


def test_detector_colours_follow_fixed_palette_order():
    assert style.detector_color("rms") == style.CATEGORICAL[0]
    assert style.detector_color("a7") == style.CATEGORICAL[3]
    assert style.detector_color("filtered") == style.CATEGORICAL[4]
    assert style.detector_color("yasa:strict") == style.detector_color("yasa")
    assert style.detector_color("unknown") == style.INK_SECONDARY
    assert len(set(style.detector_palette(style.DETECTOR_ORDER).values())) == len(
        style.DETECTOR_ORDER
    )
    assert (
        style.CONDITION_COLORS["temazepam"]
        not in style.detector_palette(style.DETECTOR_ORDER).values()
    )


def test_variants_share_their_family_colour():
    assert style.detector_color("rms_warby") == style.detector_color("rms")
    assert style.detector_color("rms@0.8") == style.detector_color("rms")
    assert style.detector_color("a7_context") == style.detector_color("a7")
    assert style.detector_color("dual_threshold_nir@1.2") == style.detector_color("dual_threshold")
    assert style.detector_family("rms_moelle2011") == "rms"


def test_detector_labels_include_variants_and_factors():
    assert style.detector_label("yasa") == "YASA"
    assert style.detector_label("rms:2.0sd") == "RMS (pilot) [2.0sd]"
    assert style.detector_label("a7@0.8") == "A7 (Lacourse 2019) ×0.8"
    assert style.detector_label("rms_a7") == "RMS confirmed by A7"
    assert style.detector_label("custom") == "custom"


def test_apply_style_and_save_figure(tmp_path):
    style.apply_style("paper")
    assert matplotlib.rcParams["axes.spines.top"] is False
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    written = style.save_figure(fig, "demo", directory=tmp_path, formats=("png",))
    plt.close(fig)
    assert written[0].exists()


def test_colormaps_are_registered():
    assert "spindlebench_blue" in matplotlib.colormaps
    assert "spindlebench_diverging" in matplotlib.colormaps
