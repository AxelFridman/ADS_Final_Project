# spindlebench

How much can we trust automatic sleep-spindle detectors?

`spindlebench` is a small research toolkit that stress-tests rule-based sleep-spindle
detectors in four complementary ways:

1. **Simulation**: synthetic EEG with spindles inserted at known positions.
2. **Expert benchmark**: agreement with spindles scored by experts in the DREAMS Spindles
   database, using the event-matching methodology of Warby et al. (2014).
3. **False-positive filtering**: a lightweight classifier that removes detector false alarms.
4. **Pharmacological case study**: whether the temazepam effect on spindle density in the
   Sleep-EDF telemetry recordings depends on the detector you choose.

The literature basis, the options we considered and the decisions we took are in
[docs/design.md](docs/design.md).

## Installation

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev,notebooks]"     # Windows: .venv\Scripts\pip
```

## Data

No database is redistributed here. Fetch them all (about 8.4 GB on disk) with

```bash
spindlebench download            # or one of: dreams | sleep-edf | sleep-cassette | a7-example
```

The cassette study takes 7.1 GB of that and feeds only the night-to-night reliability
analysis, so `spindlebench download dreams` and `spindlebench download sleep-edf` (1.3 GB)
are enough for everything else.

Files land in `data/raw/` (override with `SPINDLEBENCH_DATA_DIR`). Downloads resume after
interruptions, the Sleep-EDF files are checked against PhysioNet's SHA-256 sums, and the
DREAMS archive is unpacked with `bsdtar`/`tar`, 7-Zip, `unar` or `unrar`, whichever exists.

| Database | Content used | Source and licence |
|---|---|---|
| DREAMS Spindles (Devuyst et al., 2011) | 8 × 30 min excerpts, central channel, spindles scored by 2 experts | Zenodo record 2650142, CC BY-NC-ND 3.0 |
| Sleep-EDF Expanded, telemetry study (Kemp et al., 2000) | 22 subjects × 2 nights (placebo, temazepam), Fpz-Cz and Pz-Oz, R&K hypnograms | PhysioNet `sleep-edfx` 1.0.0, ODC-By 1.0 |
| Sleep-EDF Expanded, cassette study (Kemp et al., 2000) | 153 drug-free home nights of 78 healthy adults aged 25–101, Fpz-Cz and Pz-Oz, R&K hypnograms | PhysioNet `sleep-edfx` 1.0.0, ODC-By 1.0 |

Two quirks of DREAMS matter for every number we report: expert 1 only scored the first
~1000 s of each excerpt, and expert 2 marked every spindle with a fixed 1 s duration. Both are
handled explicitly (see the design document).

## Running the analyses

Every analysis is a cached command that writes tables to `results/` (override with
`SPINDLEBENCH_RESULTS_DIR`). Re-running reuses finished work, so interrupted runs resume.

```bash
spindlebench run dreams        # every variant against the experts, threshold sweeps, the ML filter (~15 min)
spindlebench run sleep-edf     # 44 nights x 2 channels x 2 artifact arms x 19 variants, spectra, multiverse
spindlebench run cassette      # 153 drug-free nights x 11 variants on Fpz-Cz: night-to-night reliability, age trend
spindlebench run simulation    # accuracy grid with confounders and replicated virtual trials
spindlebench run vision        # image, 1D and feature models on the same candidates, display sweep, Grad-CAM
spindlebench run --workers 6   # everything
```

`run dreams` comes first: it saves the filter that `run sleep-edf` and `run cassette` apply
to the Sleep-EDF nights. Its threshold sweeps scale every threshold of each primary detector
from ×0.5 to ×2 and tune the factor leave-one-excerpt-out, so a tuned threshold is always
scored on unseen data. Sleep-EDF nights run with their artifact epochs kept and rejected
(`--artifacts` picks one arm), because a few electrode artifacts are enough to lift a
night-level threshold above every spindle. Event tables, per-night summaries, N2 spectra and
model files stay local, since `results/` is not committed.

With `--workers 6` on a laptop, `run sleep-edf` takes about an hour per artifact arm and
`run cassette` about an hour.

`run vision` judges the DREAMS candidates from the trace itself
([docs/vision.md](docs/vision.md)). It needs the optional extra
(`pip install -e ".[vision]"`, CPU torch) and the candidates of `run dreams`, and its first run
downloads the ImageNet weights of ResNet-18. It takes 30 minutes or more on a laptop CPU; a
repeat reuses the cached embeddings and predictions (`--refresh` recomputes them) and takes about
5 minutes. Without the extra, `spindlebench run` skips it with a warning. The small image
CNN is an optional addition: `python -m spindlebench.vision comparison --image-cnn`.

## Notebooks

The notebooks in `notebooks/` are committed with their outputs, so they can be read without
re-running them.

| Notebook | What it shows |
|---|---|
| `00_data_tour` | DREAMS staging, agreement between the two experts and spindle shapes; Sleep-EDF subjects, hypnograms, N2 spectra and sleep architecture on placebo vs temazepam nights |
| `01_simulation_benchmark` | Detectors on simulated EEG with known spindles: the simulation next to real Fpz-Cz spectra, recall and precision by spindle amplitude, the published variants, how counts follow amplitude, which confounders cost F1 and which become false positives, timing errors; replicated virtual crossover trials with type-I error, power and effects that appear without any new spindle; and background changes of temazepam's size with the spindles held fixed, set beside each detector's real temazepam effect |
| `02_dreams_benchmark` | Every detector variant against the DREAMS experts: leaderboard, density tracking, what each detector misses, timing, threshold sweeps with leave-one-out tuning, the choice of gold standard and pairwise agreement |
| `03_false_positive_filter` | The learned false-positive filter: the candidate pool and its recall ceiling, which vote patterns are real spindles, a grid of models scored leave-one-excerpt-out, precision-recall and the threshold choice, calibration, feature importance, the learning curve, per-excerpt comparison with A7 and voting, examples of each outcome, and how it transfers to Sleep-EDF nights |
| `04_temazepam_multiverse` | The temazepam question on all 44 telemetry nights: reproducing the pilot's counts and 10-of-10 increases, counts versus densities, per-subject changes, every variant's effect (geometric mean ratio and GEE rate ratio), the specification curve over 304 analyses and what drives its spread, artifact rejection, how the detected spindles change, the spectral changes temazepam causes and whether each detector's effect follows them, agreement between detectors and the pilot's 10 subjects against all 22 |
| `05_cassette_reliability` | The drug-free cassette nights: who was recorded, the decline of spindle density with age as a positive control, how much the size of that decline depends on the detector, night-to-night reliability (ICC, Bland-Altman, smallest detectable change), and how each detector's temazepam effect and its spread across subjects compare with that noise, also among people of the telemetry subjects' ages |
| `06_vision` | Judging the same candidates from the trace as an image: rendered examples, a pretrained and a random-init ResNet-18 against a 1D CNN and the feature filter, every model against expert 1 next to expert 2, paired bootstrap and McNemar, decisions under changed display gain and window length, checks of rendering resolution, layout and µV scale, and Grad-CAM |

## Report

The written report is the LaTeX project in `report/`: `main.tex`, one file per section in
`report/sections/` and the figures in `report/figures/`. Build it inside `report/` with
`latexmk -pdf main.tex` (or `pdflatex main.tex` twice). CI compiles it whenever `report/`
changes and attaches the PDF to the run; [report/README.md](report/README.md) lists the
notebook chart behind every figure.

## Contributing

`main` holds released work and `develop` collects finished features. Branch from `develop`
(`feat/...`, `fix/...`, `docs/...`), open a pull request back into `develop`, and merge it once
CI passes (ruff and pytest, plus the LaTeX build when `report/` changes). `develop` reaches
`main` through a release pull request.
