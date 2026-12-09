import numpy as np

from spindlebench.vision.render import (
    INK,
    PAPER,
    SHADE,
    Display,
    candidate_columns,
    render,
    render_channels,
    render_many,
)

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


def test_channels_image_shape_dtype_and_range():
    image = render_channels(blank((100, 200)), Display(size=64, layout="channels"))
    assert image.shape == (3, 64, 64)
    assert image.dtype == np.float32
    assert image.min() >= 0.0
    assert image.max() <= 1.0


def test_render_with_channels_layout_equals_render_channels():
    display = Display(size=64, layout="channels")
    window = blank((100, 200))
    assert np.array_equal(render(window, display), render_channels(window, display))


def test_render_many_channels_stacks_colour_images():
    out = render_many(np.zeros((4, 3, N)), Display(size=64, layout="channels"))
    assert out.shape == (4, 3, 64, 64)
    assert out.dtype == np.float32


def test_channels_zero_window_draws_each_trace_on_the_full_height_midline():
    size = 64
    image = render_channels(blank(), Display(size=size, layout="channels"))
    for channel in (0, 1):
        rows = ink_rows(image[channel])
        assert rows.size > 0
        assert np.all(np.abs(rows - size // 2) <= 2)


def test_channels_third_channel_is_shade_in_candidate_columns_and_paper_elsewhere():
    size = 64
    window = blank((100, 200))
    image = render_channels(window, Display(size=size, layout="channels"))
    columns = candidate_columns(window[2], size)
    assert columns.any()
    assert not columns.all()
    assert np.all(image[2][:, columns] == SHADE)
    assert np.all(image[2][:, ~columns] == PAPER)
    assert not (image[2] == INK).any()


def test_channels_trace_channels_have_no_shade():
    image = render_channels(blank((100, 200)), Display(size=64, layout="channels"))
    assert not (image[0] == SHADE).any()
    assert not (image[1] == SHADE).any()


def test_channels_gain_makes_a_deflection_taller():
    window = blank()
    window[0] = 50.0 * np.sin(2 * np.pi * 1.0 * np.arange(N) / 100.0)
    low = ink_rows(render_channels(window, Display(layout="channels", gain=1.0))[0])
    high = ink_rows(render_channels(window, Display(layout="channels", gain=2.0))[0])
    assert (high.max() - high.min()) > (low.max() - low.min())


def test_default_layout_still_renders_a_grey_image():
    assert Display().layout == "stacked"
    assert render(blank((100, 200)), Display(size=64)).shape == (64, 64)


def varied_window():
    window = blank((100, 200))
    window[0] = 60.0 * np.sin(2 * np.pi * np.arange(N) / 80.0)
    window[1] = 20.0 * np.cos(2 * np.pi * np.arange(N) / 50.0)
    return window


def test_split_image_shape_dtype_and_range():
    image = render(varied_window(), Display(size=64, layout="split"))
    assert image.shape == (2, 32, 64)
    assert image.dtype == np.float32
    assert image.min() >= 0.0
    assert image.max() <= 1.0


def test_split_panels_are_the_stacked_image_cut_in_halves():
    window = varied_window()
    stacked = render(window, Display(size=64, broad_span=60.0, sigma_span=20.0))
    split = render(window, Display(size=64, broad_span=60.0, sigma_span=20.0, layout="split"))
    assert np.array_equal(split[0], stacked[:32])
    assert np.array_equal(split[1], stacked[32:])


def test_render_many_split_stacks_two_panel_images():
    out = render_many(np.zeros((4, 3, N)), Display(size=64, layout="split"))
    assert out.shape == (4, 2, 32, 64)
    assert out.dtype == np.float32


def test_render_many_split_matches_render_of_each_window():
    windows = np.stack([varied_window(), blank((50, 150))])
    display = Display(size=64, layout="split")
    out = render_many(windows, display)
    for window, image in zip(windows, out, strict=True):
        assert np.array_equal(image, render(window, display))


def test_shade_is_on_by_default_and_shades_candidate_columns():
    assert Display().shade is True
    image = render(blank((100, 200)), Display(size=64))
    columns = candidate_columns(blank((100, 200))[2], 64)
    assert (image == SHADE).any()
    assert np.all(image[:, columns & (image != INK).all(axis=0)] == SHADE)


def test_shade_off_draws_no_shade_in_any_layout():
    window = varied_window()
    for layout in ("stacked", "channels", "split"):
        shaded = render(window, Display(size=64, layout=layout))
        plain = render(window, Display(size=64, layout=layout, shade=False))
        assert (shaded == SHADE).any()
        assert not (plain == SHADE).any()


def test_shade_off_keeps_the_same_ink_pixels():
    window = varied_window()
    for layout in ("stacked", "channels", "split"):
        shaded = render(window, Display(size=64, layout=layout))
        plain = render(window, Display(size=64, layout=layout, shade=False))
        assert np.array_equal(shaded == INK, plain == INK)
        assert set(np.unique(plain)) <= {INK, PAPER}
