"""Redraw the report's own figures.

    PYTHONPATH=src python report/figures_src/make_figures.py [name ...]

With no arguments it redraws all of them. Each name is a module in this folder, for
example `what_is_a_spindle`. Needs the DREAMS recordings in the data folder and the
cached results the notebooks write.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

MODULES = (
    "what_is_a_spindle",
    "who_fired_where",
    "missed_small",
    "simulation_truth",
    "filter_examples",
    "temazepam_nights",
)


def main(names: list[str]) -> None:
    from _common import save

    for name in names or MODULES:
        module = importlib.import_module(name)
        print(f"--- {name}")
        print("saved", save(module.build(), module.NAME))


if __name__ == "__main__":
    main(sys.argv[1:])
