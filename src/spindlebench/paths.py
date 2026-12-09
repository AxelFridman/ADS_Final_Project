"""Filesystem locations for raw data, cached results and figures."""

from __future__ import annotations

import os
from pathlib import Path

DATA_ENV = "SPINDLEBENCH_DATA_DIR"
RESULTS_ENV = "SPINDLEBENCH_RESULTS_DIR"


def project_root() -> Path:
    """Return the repository root, found by walking up to the nearest pyproject.toml."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd()


def _from_env(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


def data_dir() -> Path:
    """Root folder of the downloaded datasets (override with SPINDLEBENCH_DATA_DIR)."""
    return _from_env(DATA_ENV, project_root() / "data" / "raw")


def dreams_dir() -> Path:
    return data_dir() / "dreams"


def sleep_edf_dir() -> Path:
    return data_dir() / "sleep-edfx"


def a7_example_dir() -> Path:
    return data_dir() / "a7-example"


def results_dir() -> Path:
    """Root folder of generated artefacts (override with SPINDLEBENCH_RESULTS_DIR)."""
    return _from_env(RESULTS_ENV, project_root() / "results")


def cache_dir() -> Path:
    return results_dir() / "cache"


def tables_dir() -> Path:
    return results_dir() / "tables"


def figures_dir() -> Path:
    return results_dir() / "figures"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
