import matplotlib
import matplotlib.pyplot as plt

from spindlebench.viz import style


def test_detector_colours_follow_fixed_palette_order():
    assert style.detector_color("rms") == style.CATEGORICAL[0]
    assert style.detector_color("a7") == style.CATEGORICAL[3]
    assert style.detector_color("yasa:strict") == style.detector_color("yasa")
    assert style.detector_color("unknown") == style.INK_SECONDARY
    assert len(set(style.detector_palette(style.DETECTOR_ORDER).values())) == len(
        style.DETECTOR_ORDER
    )


def test_detector_labels_include_variants():
    assert style.detector_label("yasa") == "YASA"
    assert style.detector_label("rms:2.0sd") == "RMS (Mölle 2002) [2.0sd]"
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
