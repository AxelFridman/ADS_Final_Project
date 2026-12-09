"""Results on disk: CSV tables (gzip for event tables) and pickled models under results/."""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Any

import pandas as pd

from spindlebench import paths


def slug(text: str) -> str:
    """File-system-safe lower-case name: 'EEG Fpz-Cz' -> 'eeg-fpz-cz', 'rms@0.8' stays."""
    return re.sub(r"[^a-z0-9@._-]+", "-", str(text).lower()).strip("-")


def results_path(*parts: str) -> Path:
    return paths.results_dir().joinpath(*parts)


def write_table(frame: pd.DataFrame, path: Path) -> Path:
    paths.ensure_dir(path.parent)
    frame.to_csv(path, index=False)
    return path


def read_table(path: Path) -> pd.DataFrame:
    """A table from write_table: only empty fields are missing, so labels such as 'null' survive."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def write_object(obj: Any, path: Path) -> Path:
    paths.ensure_dir(path.parent)
    path.write_bytes(pickle.dumps(obj))
    return path


def read_object(path: Path) -> Any:
    """Unpickle one of this project's own result files (never load files from elsewhere)."""
    return pickle.loads(path.read_bytes())
