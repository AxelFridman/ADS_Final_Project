# Report

The written report in LaTeX. `main.tex` holds the preamble, introduction, methods and
references; each results and discussion section is its own file in `sections/`, so people
editing different sections never touch the same file.

## Building

```bash
cd report
latexmk -pdf main.tex        # or run pdflatex main.tex twice
```

Any recent TeX Live or MiKTeX works. The references are written out in `main.tex`
(`thebibliography`), so there is no BibTeX step. On Overleaf, upload a zip of this folder as a
new project. Build outputs (`*.aux`, `*.log`, `main.pdf`, ...) are ignored by git, so
`git add report` only picks up sources and figures.

Every push and pull request that changes `report/` is compiled by the `report` workflow. It
fails on LaTeX errors and on undefined references or citations, and attaches the PDF to the run
(Actions → the run → Artifacts → `report`).

## Figures

Each figure is a chart from one of the committed notebooks, saved unchanged, except
`dreams_recall_amplitude.png`, which adds a duration panel to the notebook's recall chart. When
a notebook's chart changes, export it again instead of editing the PNG.

| Figure | Notebook | Chart in the notebook |
|---|---|---|
| `sim_spectrum.png` | `01_simulation_benchmark` | 2nd |
| `sim_amplitude.png` | `01_simulation_benchmark` | 4th |
| `sim_trials.png` | `01_simulation_benchmark` | 11th |
| `sim_background_sweeps.png` | `01_simulation_benchmark` | 13th |
| `sim_background_forest.png` | `01_simulation_benchmark` | 14th |
| `dreams_leaderboard.png` | `02_dreams_benchmark` | 1st |
| `dreams_recall_amplitude.png` | `02_dreams_benchmark` | 6th, plus a duration panel |
| `filter_candidates.png` | `03_false_positive_filter` | 1st |
| `filter_pr.png` | `03_false_positive_filter` | 7th |
| `filter_domain_shift.png` | `03_false_positive_filter` | 14th |
| `tem_pilot_rises.png` | `04_temazepam_multiverse` | 2nd |
| `tem_slopegraphs.png` | `04_temazepam_multiverse` | 4th |
| `tem_forest.png` | `04_temazepam_multiverse` | 5th |
| `tem_spec_curve.png` | `04_temazepam_multiverse` | 7th |
| `tem_variance.png` | `04_temazepam_multiverse` | 8th |
| `tem_artifacts.png` | `04_temazepam_multiverse` | 11th |
| `tem_events.png` | `04_temazepam_multiverse` | 12th |
| `tem_spectrum.png` | `04_temazepam_multiverse` | 13th |
| `cas_age.png` | `05_cassette_reliability` | 3rd |
| `cas_bland_altman.png` | `05_cassette_reliability` | 5th |
| `cas_noise.png` | `05_cassette_reliability` | 6th |

## Working together

Same flow as the code: branch from `develop` (`docs/report-...`), open a pull request into
`develop`, and merge it once the checks pass. Keep each paragraph on its own lines so that
diffs and merges stay readable.
