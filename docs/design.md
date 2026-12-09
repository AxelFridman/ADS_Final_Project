# Design: how trustworthy are automatic sleep-spindle detectors?

Status: accepted · Scope: whole project · Audience: the team and course staff

## 1. Problem

Spindle detectors disagree. In a pilot on 10 Sleep-EDF subjects, an RMS detector found about
29,700 spindles and YASA about 21,100. Both showed more spindles on temazepam than placebo in 10/10
subjects, but keeping only the RMS spindles that A7 also detected left 7/10 and the effect was no
longer significant. If a pharmacological conclusion depends on which detector one picks, the
detector is part of the result. We want a tool that measures how much detector choice matters, and
why.

We answer four questions:

1. **Simulation.** With spindles we insert ourselves, how many does each detector find, how many
   false alarms does it raise, and what breaks it (low amplitude, slow spindles, alpha, muscle
   artefacts, changes in background power, spindle density)?
2. **Experts.** How close is each detector to human experts on the DREAMS Spindles database when we
   score it the way Warby et al. (2014) did?
3. **Filtering.** Can a simple classifier remove false detections and raise agreement with experts?
4. **Pharmacology.** Does the temazepam effect on spindle density in Sleep-EDF survive every
   reasonable detector choice?

## 2. What the literature gives us

### 2.1 Evaluation methodology (Warby et al., 2014)

Read in full, including the supplementary pseudo-code. What we adopt:

- **By-event matching.** Each detection `D` and gold event `E` are compared by
  `O_ED = |E ∩ D| / |E ∪ D|`. Matching is one-to-one: the pair with the largest `O_ED` above
  `T_overlap` is matched first, and ties go to the temporally first pair. Matched pairs are TP,
  unmatched gold events FN, unmatched detections FP. The default is a relaxed `T_overlap = 0.2`, at
  which all groups score near their maximum F1.
- **By-sample** precision, recall, F1 and Cohen's kappa, and **by-subject** agreement (R² of
  per-subject density).
- **Group consensus rule.** Each scorer contributes a per-sample vote, and a sample belongs to the
  consensus when the mean vote exceeds `T_gc`. Experts used `T_egc = 0.25`. Combining automated
  detectors with `T_agc = 0.5` gave F1 = 0.54, only slightly better than the best single detector.
- **Reference numbers.** Individual experts reached F1 = 0.75 ± 0.06 against the consensus (0.67
  leave-one-out). Six automated detectors reached 0.21–0.52, and tuning them on the evaluation data
  still capped at 0.53. Mean agreement between detectors was only F1 = 0.32 ± 0.16. The
  Mölle-type RMS detector over-estimated density by more than 7×.
- **Spindle characterisation.** Frequency is the sampling rate divided by the mean inter-peak
  interval of the 11–16 Hz signal, amplitude is the maximum peak-to-peak value, and symmetry is the
  relative position of that peak.

### 2.2 Detector specifications

Each detector was read from its primary implementation: the A7 MATLAB release and its SUMO Python
port, YASA 0.7.0 `detection.py`, the Warby supplementary pseudo-code and Wonambi's `spindle.py`.

| Detector | Band | Feature | Threshold | Duration | Notes |
|---|---|---|---|---|---|
| **RMS** (Mölle 2002) | 11–16 Hz (pilot) · 12–15 Hz (paper) | moving RMS of the band-passed signal | pilot and Wonambi: mean + 1.5 SD of the RMS · Warby: 1.5 × SD of the filtered signal | 0.5–2 s (pilot) · 0.5–3 s (paper) | statistics on NREM samples |
| **Dual threshold** (Andrillon 2011 / Nir 2011 / Ray 2015) | 11–16 Hz (pilot) · 9.2–16.8 Hz (Nir) | Hilbert envelope, Gaussian-smoothed (σ = 40 ms) | detect above mean + 3 SD, extend edges to mean + 0.5 SD (pilot) or + 1 SD (Nir) | 0.5–2 s | Ray 2015 uses complex demodulation with z = 2.3 / 0.1 |
| **YASA** 0.7.0 | sigma 12–15 Hz FIR (−6 dB at 11.25/15.75), broad 1–30 Hz | relative power (2 s STFT, 0.2 s step) ≥ 0.2 · moving correlation (0.3 s) ≥ 0.65 · moving RMS ≥ mean + 1.5 × 10 %-trimmed SD (capped at 10 µV) | 100 ms-smoothed count of satisfied criteria must be **> 2**, i.e. effectively all three since the 2022 fix | 0.5–2 s, merge < 500 ms | default stages N1–N3 |
| **A7** (Lacourse 2019) | sigma 11–16 Hz (Butterworth order 20, zero-phase), broad 4.5–30 Hz | 0.3 s windows, 0.1 s step: log10 absolute sigma power · z-scored log relative sigma power · z-scored log sigma covariance · sigma correlation | 1.25 · 1.6 · 1.3 · 0.69 | 0.3–2.5 s | all four exceeded at least once, edges where absolute power and covariance stay above threshold; z-scores from a 30 s baseline of valid N2 windows restricted to the 10th–90th percentile; optional slow-ratio context classifier (0.5–8 vs 16–30 Hz, threshold 0.9); designed for 100 Hz |

The same paper can yield different detectors. Mölle's threshold is read as "mean + 1.5 SD of the
RMS" by Wonambi and the pilot, and as "1.5 × SD of the filtered signal" by Warby. YASA's
documentation says "two of three" while its code requires all three. These ambiguities become
explicit variants in our multiverse.

### 2.3 Data (verified on the downloaded files)

- **DREAMS Spindles** (Devuyst et al., 2011; CC BY-NC-ND 3.0, never redistributed).
  - 8 excerpts of 30 min from patients aged 31–53 with insomnia, restless legs or apnoea.
  - Central channel C3-A1 (excerpts 1 and 3) or Cz-A1, at 100, 200 or 50 Hz.
  - Hypnograms use R&K codes per 5 s (5 W, 4 REM, 3 S1, 2 S2, 1 S3, 0 S4, −1 movement, −2/−3
    unknown).
  - **Expert 1 scored only the first ~1000 s of every excerpt** (last mark at 878–996 s), with
    real durations of 0.39–1.89 s.
  - **Expert 2 scored excerpts 1–6 over the full 30 min with fixed 1 s marks.**
  - 90 % of expert-1 and 98 % of expert-2 spindles fall in N2/N3.
- **Sleep-EDF Expanded, telemetry** (Kemp et al., 2000).
  - 22 subjects × 2 nights (temazepam vs placebo), all 44 PSG and 44 hypnogram files
    SHA-256-verified.
  - Fpz-Cz and Pz-Oz EEG at 100 Hz; R&K hypnograms in 30 s epochs.
  - `ST-subjects.xls` gives which night (1 or 2) was placebo or temazepam and the lights-off times.
    The night number is the fifth digit of the record name.

## 3. Options and decisions

### 3.1 How to implement the detectors

| Option | For | Against |
|---|---|---|
| Wrap Wonambi for everything | reference implementations | heavy GUI-oriented dependency, slow on 9 h nights, hard to sweep thresholds |
| Re-implement everything | uniform API, vectorised, sweepable | risk of drifting from the originals |
| **Hybrid (chosen)** | YASA through the official package; RMS, dual threshold and A7 re-implemented from their published code, with unit tests on synthetic signals and a cross-check against the A7 reference example | more code to own |

All detectors share one interface, `detect(signal, sf, mask) -> events`. The mask defines the
samples used for baseline statistics and where detections may occur.

### 3.2 Detector variants (multiverse axes)

- RMS: threshold definition (mean + k·SD of RMS vs k·SD of the filtered signal), k ∈ {1.0, 1.5,
  2.0}, band 11–16 vs 12–15 Hz.
- Dual threshold: detection k ∈ {2.5, 3, 3.5}, edges 0.5 vs 1 SD.
- YASA: package defaults vs our common stage mask, and threshold scaling.
- A7: with and without the context classifier, and threshold scaling.
- Consensus: Warby's group rule over the four detectors at `T_agc = 0.5`.
- ML-filtered candidates (§3.6).

### 3.3 Gold standard on DREAMS

| Option | For | Against |
|---|---|---|
| Expert 1 only | all 8 excerpts, real boundaries | only the first ~1000 s; one rater |
| Expert 2 only | full 30 min | 6 excerpts; fixed 1 s marks penalise IoU |
| **Warby consensus at T_gc = 0.25 (chosen)** | follows the reference method; with two raters this is their union | inherits both raters' errors |
| Intersection (T_gc > 0.5) | high-confidence spindles | very few events |

The primary analysis uses the union within the window both experts could score: the first 1000 s,
excerpts 1–6 with both experts and 7–8 with expert 1. It is restricted to N2/N3 for both gold and
detections, and excluded counts are reported. Expert 1, expert 2 and the intersection are
sensitivity analyses. Expert 2 vs expert 1 gives the human ceiling.

### 3.4 Matching and metrics

The primary metric is Warby by-event F1 at `T_overlap = 0.2`. Sensitivity analyses cover an IoU
sweep from 0.05 to 0.9, by-sample F1 and kappa, onset/offset errors of matched pairs, duration
bias, and the count ratio of detected to gold events. Results are reported per excerpt and pooled
(events summed).

### 3.5 Threshold tuning

Defaults are what a researcher would run, so they are the primary result. Threshold sweeps give
precision–recall curves with the default operating point marked. To estimate how well a tuned
threshold generalises without cheating, we tune on seven excerpts and test on the held-out one
(leave-one-excerpt-out). Warby only reported the over-fitted maximum.

### 3.6 Machine-learning filter

| Option | For | Against |
|---|---|---|
| **Post-hoc classifier on candidate events (chosen)** | small data, interpretable, plugs into any detector | bounded by candidate recall |
| Sample- or window-level segmentation | no candidate stage | needs far more labels |
| Deep detector (SUMO / DOSED style) | state of the art | about 4 h of labels is far too little; opaque |

- **Candidates:** the union of the four detectors' outputs, merged when overlapping, to maximise
  recall. Each candidate carries which detectors voted for it, so the model learns a weighted
  generalisation of Warby's consensus rule.
- **Features:** duration; amplitude; sigma RMS and its ratio to the local background; relative
  sigma power; A7's four features; frequency; oscillation count; symmetry; delta, alpha and beta
  context power; detector votes.
- **Models:** logistic regression, random forest, gradient boosting.
- **Validation:** leave-one-excerpt-out, with the operating threshold chosen inside the training
  folds.
- **Second experiment:** train on simulation and test on DREAMS.
- **Transfer:** the DREAMS-trained model is applied to Sleep-EDF with an explicit domain-shift
  caveat: Fpz-Cz vs C3/Cz-A1, healthy telemetry vs patients.

### 3.7 Simulation

| Option | For | Against |
|---|---|---|
| White or pink noise | trivial | unrealistic spectrum |
| **Aperiodic 1/f^β background plus oscillatory and artefact components (chosen)** | full control and known truth | still synthetic |
| Real EEG with injected spindles | realistic background | unlabeled real spindles corrupt precision |

Real-background injection is kept as a recall-only realism check.

**Spindles:** waxing–waning (Hann or Gaussian) sinusoids. Parameter distributions come from Warby's
gold standard: duration mostly 0.5–1 s (mean 0.75 s), frequency 13.3 ± 1.0 Hz, peak-to-peak
amplitude 27 ± 11 µV, density about 2.3/min.

**Experiments:**
- SNR sweep (detection curves);
- frequency sweep 9–17 Hz (band edges; slow frontal spindles);
- duration sweep;
- density sweep (self-normalising thresholds);
- confounders: alpha bursts, EMG bursts, K-complexes;
- broadband or beta background increase with spindles held fixed (spurious drug effects);
- a **virtual drug trial**: n paired subjects, a true density change and a background change, run
  many times to estimate each detector's power, type-I error and bias.

### 3.8 Temazepam analysis

- **Records:** placebo vs temazepam night per subject from `ST-subjects.xls`, cropped from lights
  off, R&K mapped to AASM.
- **Primary outcome:** spindle density in N2 (per minute) on Fpz-Cz.
- **Secondary outcomes:** density in N2+N3, count, amplitude, frequency, duration, Pz-Oz, and
  detector-free relative sigma power (Warby found it tracked density better than detectors).
- **Statistics:** Wilcoxon signed-rank (primary), paired t-test, sign test (k of n subjects
  increased), Cohen's dz, Hodges–Lehmann shift and percentage change with bootstrap CIs. As a
  robustness check, a Poisson/negative-binomial GEE on counts with log N2 minutes as offset.
- **Artifacts:** a night-level mean + k·SD threshold breaks on nights with electrode artifacts.
  On the Pz-Oz placebo nights of subjects 4 and 6, 16% and 4% of N2/N3 epochs reach 500 µV and
  RMS finds almost no spindles, which manufactures a drug effect. Every night therefore runs
  twice: with artifacts kept, and with epochs rejected when their log SD lies beyond 4 scaled
  MADs of the median sleep epoch or a sample exceeds 500 µV.
- **Multiverse:** detector variant × threshold × channel × stage set × artifact handling, shown as
  a specification curve. Effect sizes are the quantity of interest; p-values are descriptive.
- **Noise floor:** the 153 drug-free cassette nights (78 healthy adults aged 25–101, artifacts
  rejected) give each variant's night-to-night reliability (ICC, limits of agreement, smallest
  detectable change) and its age trend, a positive control since spindle density falls with age.
- **Pilot replication:** the "A7-confirmed RMS" analysis on the same 10 subjects and on all 22.
- **Agreement:** detectors compared with each other on the nights, as in Warby's Table 1.

### 3.9 Engineering

- `src/spindlebench` package with one module per concern (`events`, `dsp`, `staging`,
  `recording`, `io`, `detectors`, `evaluation`, `simulation`, `features`, `ml`, `analysis`,
  `viz`) and a CLI that runs each pipeline and caches tables under `results/`.
- Notebooks import the package, contain almost no markdown and no code comments, and are executed
  with outputs so the figures are visible on GitHub.
- One PR per concern, each with small commits, tests and CI (ruff plus pytest on synthetic data).
- `data/`, `results/` and the LaTeX `report/` are gitignored.

## 4. Risks

| Risk | Mitigation |
|---|---|
| Re-implementations differ from originals | port from published code; unit tests on synthetic spindles; compare against the A7 reference example and YASA where they overlap |
| Circular validation | experts are the only gold standard; thresholds tuned only within leave-one-excerpt-out folds; A7 never used as truth |
| DREAMS heterogeneity (50–200 Hz, C3 vs Cz, patients) | resample to 100 Hz; report per excerpt; note that excerpt 3 at 50 Hz has no content above 25 Hz |
| Domain shift DREAMS → Sleep-EDF | scale-free features; report the ML-filtered detector as exploratory on Sleep-EDF |
| Many specifications → false positives | specification curve and effect sizes, not hunting for p < 0.05 |
| Small n (22 pairs) | exact or permutation tests, bootstrap CIs, sign counts |

## References

- Andrillon T, Nir Y, Staba RJ, et al. (2011). Sleep spindles in humans: insights from
  intracranial EEG and unit recordings. *J Neurosci* 31(49):17821–17834.
- Devuyst S, Dutoit T, Stenuit P, Kerkhofs M (2011). Automatic sleep spindles detection —
  overview and development of a standard proposal assessment method. *IEEE EMBC* 1713–1716.
- Kemp B, Zwinderman AH, Tuk B, Kamphuisen HAC, Oberyé JJL (2000). Analysis of a sleep-dependent
  neuronal feedback loop: the slow-wave microcontinuity of the EEG. *IEEE Trans Biomed Eng*
  47(9):1185–1194.
- Lacourse K, Delfrate J, Beaudry J, Peppard P, Warby SC (2019). A sleep spindle detection
  algorithm that emulates human expert spindle scoring. *J Neurosci Methods* 316:3–11.
- Mölle M, Marshall L, Gais S, Born J (2002). Grouping of spindle activity during slow
  oscillations in human non-rapid eye movement sleep. *J Neurosci* 22(24):10941–10947.
- Nir Y, Staba RJ, Andrillon T, et al. (2011). Regional slow waves and spindles in human sleep.
  *Neuron* 70(1):153–169.
- Ray LB, Sockeel S, Soon M, et al. (2015). Expert and crowd-sourced validation of an
  individualized sleep spindle detection method employing complex demodulation. *Front Hum
  Neurosci* 9:507.
- Simonsohn U, Simmons JP, Nelson LD (2020). Specification curve analysis. *Nat Hum Behav*
  4:1208–1214.
- Steegen S, Tuerlinckx F, Gelman A, Vanpaemel W (2016). Increasing transparency through a
  multiverse analysis. *Perspect Psychol Sci* 11(5):702–712.
- Vallat R, Walker MP (2021). An open-source, high-performance tool for automated sleep staging.
  *eLife* 10:e70092.
- Warby SC, Wendt SL, Welinder P, et al. (2014). Sleep-spindle detection: crowdsourcing and
  evaluating performance of experts, non-experts and automated methods. *Nat Methods*
  11(4):385–392.
