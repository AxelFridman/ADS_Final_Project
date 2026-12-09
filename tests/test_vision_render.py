import numpy as np

from spindlebench.vision.render import INK, PAPER, SHADE, Display, render, render_many

N = 500


def blank(extent=None):
    window = np.zeros((3, N))
    if extent is not None:
        window[2, extent[0] : extent[1]] = 1.0
    return window


def ink_rows(image):
    return np.flatnonzero((image == INK).any(axis=1))


def test_render_shape_dtype_and_range():
    image = render(blank((100, 200)))
    assert image.shape == (224, 224)
    assert image.dtype == np.float32
    assert image.min() >= 0.0
    assert image.max() <= 1.0


def test_render_many_stacks_images():
    out = render_many(np.zeros((4, 3, N)), Display(size=64))
    assert out.shape == (4, 64, 64)
    assert out.dtype == np.float32


def test_zero_window_draws_on_each_midline():
    image = render(blank())
    size = image.shape[0]
    rows = ink_rows(image)
    top = rows[rows < size // 2]
    bottom = rows[rows >= size // 2]
    assert np.all(np.abs(top - size // 4) <= 3)
    assert np.all(np.abs(bottom - 3 * size // 4) <= 3)
    assert top.size > 0
    assert bottom.size > 0


def test_candidate_columns_are_shaded_and_others_are_not():
    image = render(blank((100, 200)))
    inside = np.arange(60, 80)
    outside = np.r_[0:30, 120:224]
    assert np.all(image[0, inside] == SHADE)
    assert np.all(image[-1, inside] == SHADE)
    assert set(np.unique(image[:, outside])) <= {PAPER, INK}


def test_doubling_gain_doubles_the_vertical_extent():
    t = np.arange(N) / 100.0
    window = blank()
    window[0] = 50.0 * np.sin(2 * np.pi * 1.0 * t)
    half = 112
    low = ink_rows(render(window, Display(gain=1.0)))
    high = ink_rows(render(window, Display(gain=2.0)))
    low = low[low < half]
    high = high[high < half]
    ratio = (high.max() - high.min()) / (low.max() - low.min())
    assert 1.7 < ratio < 2.3


def test_overrange_values_clip_at_the_panel_edge():
    window = blank()
    window[0] = 1000.0 * np.sin(2 * np.pi * 1.0 * np.arange(N) / 100.0)
    image = render(window)
    rows = ink_rows(image)
    top = rows[rows < 112]
    bottom = rows[rows >= 112]
    assert top.min() == 0
    assert top.max() == 111
    assert np.all(np.abs(bottom - 168) <= 3)


def test_noise_trace_is_continuous_in_every_column():
    rng = np.random.default_rng(0)
    window = blank()
    window[0] = rng.normal(0.0, 30.0, N)
    window[1] = rng.normal(0.0, 12.0, N)
    image = render(window)
    assert np.all((image[:112] == INK).any(axis=0))
    assert np.all((image[112:] == INK).any(axis=0))


def test_display_spans_divide_by_gain():
    assert Display().spans() == (100.0, 40.0)
    assert Display(gain=2.0).spans() == (50.0, 20.0)
    assert Display(broad_span=80.0, sigma_span=30.0, gain=4.0).spans() == (20.0, 7.5)
