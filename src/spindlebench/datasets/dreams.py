"""Loader for the DREAMS Spindles database (Devuyst et al., 2011; CC BY-NC-ND 3.0)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from spindlebench import paths
from spindlebench.dsp import resample
from spindlebench.events import make_events
from spindlebench.recording import Recording
from spindlebench.staging import MOVEMENT, N1, N2, N3, REM, UNKNOWN, WAKE, Hypnogram

EXCERPTS = tuple(range(1, 9))
EXCERPT_DURATION = 1800.0
HYPNOGRAM_EPOCH = 5.0
EXPERT1_SCORED_UNTIL = 1000.0
EXPERTS_WITH_SECOND_SCORER = (1, 2, 3, 4, 5, 6)
SAMPLING_RATES = {1: 100.0, 2: 200.0, 3: 50.0, 4: 200.0, 5: 200.0, 6: 200.0, 7: 200.0, 8: 200.0}

STAGE_CODES = {
    5: WAKE,
    4: REM,
    3: N1,
    2: N2,
    1: N3,
    0: N3,
    -1: MOVEMENT,
    -2: UNKNOWN,
    -3: UNKNOWN,
}


def default_root() -> Path:
    return paths.dreams_dir() / "extracted"


def read_scoring(path: Path) -> pd.DataFrame:
    """Parse a `start duration` scoring file whose first line is a bracketed header."""
    lines = Path(path).read_text(encoding="latin-1").splitlines()[1:]
    rows = [line.split() for line in lines if line.strip()]
    starts = np.array([float(row[0]) for row in rows])
    durations = np.array([float(row[1]) for row in rows])
    return make_events(starts, starts + durations)


def read_hypnogram(path: Path) -> Hypnogram:
    """Parse a DREAMS hypnogram: one R&K-coded integer per 5 s epoch."""
    values = Path(path).read_text(encoding="latin-1").split()[1:]
    labels = np.array([STAGE_CODES[int(value)] for value in values], dtype=object)
    return Hypnogram(labels, epoch_length=HYPNOGRAM_EPOCH)


def read_signal(path: Path) -> tuple[np.ndarray, str]:
    """Read the scored central channel (microvolts) and its name from `excerptN.txt`."""
    with open(path, encoding="latin-1") as handle:
        channel = handle.readline().strip().strip("[]")
        values = np.loadtxt(handle, dtype=float)
    return values, channel


def scored_windows(number: int) -> dict[str, tuple[float, float]]:
    """Time span each scorer actually annotated; expert 1 stopped after ~1000 s in every excerpt."""
    windows = {"expert1": (0.0, EXPERT1_SCORED_UNTIL), "automatic": (0.0, EXCERPT_DURATION)}
    if number in EXPERTS_WITH_SECOND_SCORER:
        windows["expert2"] = (0.0, EXCERPT_DURATION)
    return windows


def load_excerpt(
    number: int, root: Path | None = None, target_sf: float | None = 100.0
) -> Recording:
    """Load one excerpt with its hypnogram and the expert and automatic annotations."""
    if number not in EXCERPTS:
        raise ValueError(f"DREAMS excerpts are numbered 1-8, got {number}")
    folder = Path(root) if root is not None else default_root()
    signal, channel = read_signal(folder / f"excerpt{number}.txt")
    original_sf = SAMPLING_RATES[number]
    expected = round(EXCERPT_DURATION * original_sf)
    trimmed = max(signal.size - expected, 0)
    signal = signal[:expected]
    sf = original_sf
    if target_sf is not None and not np.isclose(original_sf, target_sf):
        signal = resample(signal, original_sf, target_sf)
        sf = float(target_sf)
    annotations = {"expert1": read_scoring(folder / f"Visual_scoring1_excerpt{number}.txt")}
    second = folder / f"Visual_scoring2_excerpt{number}.txt"
    if second.exists():
        annotations["expert2"] = read_scoring(second)
    automatic = folder / f"Automatic_detection_excerpt{number}.txt"
    if automatic.exists():
        annotations["automatic"] = read_scoring(automatic)
    return Recording(
        id=f"excerpt{number}",
        signal=signal,
        sf=sf,
        channel=channel,
        hypnogram=read_hypnogram(folder / f"Hypnogram_excerpt{number}.txt"),
        annotations=annotations,
        meta={
            "database": "DREAMS",
            "excerpt": number,
            "original_sf": original_sf,
            "trimmed_samples": trimmed,
            "scored_windows": scored_windows(number),
        },
    )


def load_all(root: Path | None = None, target_sf: float | None = 100.0) -> list[Recording]:
    return [load_excerpt(number, root, target_sf) for number in EXCERPTS]
