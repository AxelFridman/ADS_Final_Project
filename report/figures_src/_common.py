"""Shared pieces for the scripts that draw the report's own figures.

Every figure is drawn at the width of the report's text block and included at that width, so
tick and axis labels keep the size they are given here and read as large as the body text.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from spindlebench.datasets.dreams import load_all
from spindlebench.paths import results_dir

DETECTORS = ("rms", "dual_threshold", "yasa", "a7")
LABELS = {"rms": "RMS", "dual_threshold": "Dual threshold", "yasa": "YASA", "a7": "A7"}
FILTER_LABEL = "Our filter"
WIDTH = 6.77
NOTE = 9.5
FIGURES = Path(__file__).resolve().parent.parent / "figures"
N_GOLD = 355


def dreams_records(target_sf: float = 200.0) -> dict[int, object]:
    """DREAMS recordings keyed by excerpt number."""
    return {int("".join(c for c in r.id if c.isdigit())): r for r in load_all(target_sf=target_sf)}


def detector_events(name: str, excerpt: int) -> pd.DataFrame:
    """Events one detector wrote for one DREAMS excerpt."""
    return pd.read_csv(results_dir() / "dreams" / "events" / name / f"excerpt{excerpt}.csv.gz")


def save(fig, name: str) -> Path:
    """Write a figure into report/figures at the size the report expects."""
    path = FIGURES / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    return path
