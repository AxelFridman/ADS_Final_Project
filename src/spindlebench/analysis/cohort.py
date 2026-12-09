"""Subject sets of the Sleep-EDF telemetry study (22 subjects, placebo and temazepam nights)."""

from __future__ import annotations

import pandas as pd

PILOT_SIZE = 10


def complete_subjects(records: pd.DataFrame) -> list[int]:
    """Subjects with both a placebo and a temazepam night."""
    conditions = records.groupby("subject")["condition"].nunique()
    return sorted(int(s) for s in conditions[conditions == 2].index)


def pilot_subjects(records: pd.DataFrame, size: int = PILOT_SIZE) -> list[int]:
    """The `size` lowest-numbered complete subjects.

    The pilot does not name its ten subjects; the first ten by number is the natural
    reading of "the first 10 subjects" and is used throughout.
    """
    return complete_subjects(records)[:size]


def subject_sets(records: pd.DataFrame, size: int = PILOT_SIZE) -> dict[str, list[int]]:
    return {"pilot": pilot_subjects(records, size), "all": complete_subjects(records)}
