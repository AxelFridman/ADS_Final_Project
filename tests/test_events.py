import numpy as np
import pandas as pd
import pytest

from spindlebench import events as ev


def test_make_events_sorts_and_adds_duration():
    table = ev.make_events([5.0, 1.0], [6.5, 2.0], peak=[5.5, 1.5])
    assert table["start"].tolist() == [1.0, 5.0]
    assert table["duration"].tolist() == pytest.approx([1.0, 1.5])
    assert table["peak"].tolist() == [1.5, 5.5]


@pytest.mark.parametrize(
    "starts, ends",
    [([1.0], [0.5]), ([1.0, 2.0], [3.0]), ([np.nan], [1.0])],
)
def test_make_events_rejects_invalid_input(starts, ends):
    with pytest.raises(ValueError):
        ev.make_events(starts, ends)


def test_make_events_rejects_mismatched_extra_column():
    with pytest.raises(ValueError):
        ev.make_events([0.0, 1.0], [0.5, 1.5], peak=[0.2])


def test_validate_events_requires_columns():
    with pytest.raises(ValueError):
        ev.validate_events(pd.DataFrame({"start": [0.0]}))


def test_mask_roundtrip_is_exact():
    sf = 100.0
    mask = np.zeros(1000, dtype=bool)
    mask[100:180] = True
    mask[500:650] = True
    mask[999] = True
    table = ev.events_from_mask(mask, sf)
    assert table["start"].tolist() == pytest.approx([1.0, 5.0, 9.99])
    assert table["end"].tolist() == pytest.approx([1.8, 6.5, 10.0])
    np.testing.assert_array_equal(ev.events_to_mask(table, mask.size, sf), mask)


def test_events_from_empty_mask():
    assert ev.events_from_mask(np.zeros(10, dtype=bool), 100.0).empty


def test_events_to_mask_clips_out_of_range_events():
    table = ev.make_events([-1.0, 0.95], [0.05, 3.0])
    mask = ev.events_to_mask(table, 100, 100.0)
    assert mask[:5].all() and not mask[5:95].any() and mask[95:].all()


def test_merge_close_events_merges_gaps_and_overlaps():
    table = ev.make_events([0.0, 1.1, 1.15, 5.0], [1.0, 1.2, 2.0, 6.0])
    merged = ev.merge_close_events(table, max_gap=0.3)
    assert merged["start"].tolist() == pytest.approx([0.0, 5.0])
    assert merged["end"].tolist() == pytest.approx([2.0, 6.0])


def test_merge_close_events_keeps_distant_events():
    table = ev.make_events([0.0, 2.0], [1.0, 3.0])
    assert len(ev.merge_close_events(table, max_gap=0.5)) == 2


def test_filter_by_duration_bounds_are_inclusive():
    table = ev.make_events([0, 2, 5], [0.5, 4.0, 5.2])
    kept = ev.filter_by_duration(table, 0.5, 2.0)
    assert kept["duration"].tolist() == pytest.approx([0.5, 2.0])


def test_restrict_to_mask_uses_fraction_inside():
    sf = 10.0
    allowed = np.zeros(100, dtype=bool)
    allowed[:50] = True
    table = ev.make_events([1.0, 4.5, 7.0], [2.0, 5.5, 8.0])
    np.testing.assert_allclose(ev.fraction_inside(table, allowed, sf), [1.0, 0.5, 0.0])
    assert ev.restrict_to_mask(table, allowed, sf, 0.5)["start"].tolist() == [1.0, 4.5]
    assert ev.restrict_to_mask(table, allowed, sf, 0.6)["start"].tolist() == [1.0]


def test_clip_shift_and_density():
    table = ev.make_events([1.0, 9.0], [3.0, 12.0], peak=[2.0, 10.0])
    clipped = ev.clip_to_window(table, 2.0, 10.0)
    assert clipped["start"].tolist() == [2.0, 9.0]
    assert clipped["end"].tolist() == [3.0, 10.0]
    moved = ev.shift(table, -1.0)
    assert moved["peak"].tolist() == [1.0, 9.0]
    assert ev.density_per_minute(table, 0.5) == 4.0
    assert np.isnan(ev.density_per_minute(table, 0.0))


def test_overlaps_any_agrees_with_brute_force():
    rng = np.random.default_rng(3)
    starts = rng.uniform(0, 100, 60)
    some = ev.make_events(starts, starts + rng.uniform(0.1, 3.0, 60))
    starts = rng.uniform(0, 100, 40)
    others = ev.make_events(starts, starts + rng.uniform(0.1, 5.0, 40))
    brute = [
        bool(np.any((others["start"] < row.end) & (others["end"] > row.start)))
        for row in some.itertuples()
    ]
    assert ev.overlaps_any(some, others).tolist() == brute
    assert ev.overlaps_any(some, ev.empty_events()).sum() == 0
