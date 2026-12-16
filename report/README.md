# Report

The written report in LaTeX. `main.tex` holds the preamble, the title block, the introduction
and the references; each section is its own file in `sections/`, so people editing different
sections never touch the same file.

The report is five pages of body plus references. It is written for a reader who has never seen
a spindle, so it leans on figures and examples rather than on method detail; the notebooks are
where the method lives.

## Building

```bash
cd report
latexmk -pdf main.tex        # or run pdflatex main.tex twice
```

Any recent TeX Live or MiKTeX works, with `tikz` installed (one figure is drawn in TikZ). The
references are written out in `main.tex` (`thebibliography`), so there is no BibTeX step. On
Overleaf, upload a zip of this folder as a new project. Build outputs (`*.aux`, `*.log`,
`main.pdf`, ...) are ignored by git, so `git add report` only picks up sources and figures.

Every push and pull request that changes `report/` is compiled by the `report` workflow. It
fails on LaTeX errors and on undefined references or citations, and attaches the PDF to the run
(Actions → the run → Artifacts → `report`).

## Figures

Every figure except the pipeline diagram is drawn by a script in `figures_src/`, which reads the
same cached results the notebooks write. To redraw them all:

```bash
PYTHONPATH=src python report/figures_src/make_figures.py
```

Pass one or more module names to redraw only those, for example `make_figures.py missed_small`.
Each script writes straight into `figures/` at the size the report expects, so a redraw is a
clean diff.

| Figure | Drawn by | Needs |
|---|---|---|
| `what_is_a_spindle.png` | `figures_src/what_is_a_spindle.py` | the DREAMS recordings |
| `who_fired_where.png` | `figures_src/who_fired_where.py` | `results/dreams/events/` |
| `missed_small.png` | `figures_src/missed_small.py` | `results/dreams/events/` |
| `simulation_truth.png` | `figures_src/simulation_truth.py` | `results/simulation/trials.csv` |
| `filter_examples.png` | `figures_src/filter_examples.py` | `results/dreams/predictions.csv` |
| `temazepam_nights.png` | `figures_src/temazepam_nights.py` | `results/sleep-edf/nights.csv` |

The pipeline diagram in section 4 is drawn in TikZ inside `sections/filter.tex`.

Figures are drawn at the width of the report's text block and included with `width=\textwidth`,
so they are never scaled and their tick labels keep the size they were given. That size comes
from `apply_style("report")` in `spindlebench.viz.style`, which matches the body text. Do not
include a report figure at a fraction of `\textwidth`: it shrinks the labels.

Charts that earlier drafts used are not kept here; every one of them is a chart in one of the
notebooks, so export it again rather than restoring a PNG.

## Working together

Same flow as the code: branch from `develop` (`docs/report-...`), open a pull request into
`develop`, and merge it once the checks pass. Keep each paragraph on its own lines so that
diffs and merges stay readable.
