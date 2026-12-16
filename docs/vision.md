# Design: judging spindle candidates by looking at the trace

Status: accepted · Scope: computer-vision extension · Audience: the team and course staff

## Results in short

Added after the runs. The sections below are the design as accepted; the details of each result
are in [notebooks/06_vision.ipynb](../notebooks/06_vision.ipynb) and under [Decisions](#decisions).

**A picture of the candidate did not help.** The image model stays below the feature filter. Its
edge over a 1D network comes mostly from ImageNet pretraining, and its decisions depend on how the
trace is drawn.

| Model (same 428 candidates, leave-one-excerpt-out) | F1 vs expert union | F1 vs expert 1, excerpts 1–6 |
|---|---|---|
| Feature filter without votes | 0.789 | 0.778 |
| Feature filter (repo, with votes) | 0.778 | 0.758 |
| Image: frozen ImageNet ResNet-18 + logistic | 0.757 | 0.743 |
| Image: the same with random weights (3 seeds) | 0.719 | 0.705 |
| 1D CNN trained from scratch (3 seeds) | 0.708 | 0.688 |
| Expert 2 | — | 0.702 |

- **Image against the filter:** ΔF1 −0.032 (95 % CI −0.069 to 0.006), McNemar p = 0.002.
- **Image against 1D:** +0.030 to +0.067 over the three seeds, every CI including 0.
- **Experts:** only the last column is comparable with expert 2. On it the models are comparable to
  a second expert.
- **Display:** at double gain 61 % of the image model's decisions flip (1D network 36–42 %), and
  with 10 s in the same image it rejects almost everything.
- **Other renderings** (448 px, colour channels, 3 s crop, tighter µV scale, one image per trace):
  none beats the 5 s, ±100 / ±40 µV display or the filter (decisions 17–19).
- **Limit:** the network was never trained on EEG, since fine-tuning was out of reach on CPU. The
  result does not rule out a trained image model.

## 1. Question

Experts score spindles by looking at a plotted trace at a fixed display scale. Does a model that
sees the same picture judge candidates better than the same kind of model on the raw 1D signal, or
than the existing feature-based filter (§3.6 of [design.md](design.md))?

Secondary question: does the image model change its decisions when only the display changes
(µV per division, window length), and is it more or less sensitive than the 1D model to the
equivalent change in its input?

We do not claim that images work for EEG events; Fraiwan (2024) showed that. The contribution is a
controlled comparison on identical events, with honest validation and an expert-style metric.

## 2. What the literature gives us

### 2.1 Fraiwan (2024), PLOS ONE: object detection on EEG images

Read in full.

- **Data:**
  - Spindles come from MASS SS2 (19 full nights, 256 Hz, one expert).
  - K-complexes come from the DREAMS K-complex database (10 × 30 min, 200 Hz).
  - The DREAMS spindle database is not used.
- **Images:**
  - Each image is a 5 s non-overlapping view, plotted at the native sampling rate with no
    resampling or filtering.
  - This gives 1,044 spindle images and 271 K-complex images.
  - Augmentation is x/y scaling of 0.9–1.1, translation of ±30 px and colour jitter.
- **Models:** Faster R-CNN (8 backbones), YOLOv4 (6) and YOLOX (2), all ImageNet/COCO-pretrained.
  All layers are retrained (SGDM, lr 0.001, batch 2, 30 epochs). 144 runs took two months.
  Faster R-CNN with ResNet-18 took 71 min per training run.
- **Splits:**
  - The main results use random image splits of 50/10/40, 60/10/30 and 80/10/10.
  - 5-fold CV gives spindle AP@50 of 97.9 ± 1.4 %.
  - One model (Faster R-CNN with VGG19) was also tested on subjects not seen in training:
    spindle mAP@50 98.4 %, K-complex mAP@50 85.4 %.
  - So high precision does hold across subjects within MASS.
- **Metric:** COCO-style AP over images at IoU 0.5/0.6/0.7.
- **Stated limitations:**
  - The models "failed to accurately detect" events on other, unseen datasets.
  - The reference montage of the data is unknown.
  - Balancing classes by augmentation inflates the scores.
- **What still holds after the full text:**
  - AP is computed over images that contain events. The paper does not score false alarms over
    stretches without events, or event-level F1 over a whole recording, so its numbers are not
    comparable to Warby's F1.
  - There is no 1D-signal or feature-based model trained on the same data. The comparison with
    other methods uses numbers reported in the literature.
  - The amplitude scale of the plots (µV per pixel) is not reported. The y-scaling augmentation of
    ±10 % implies the models were trained for a narrow range of display gain. How decisions depend
    on the display is not studied.
  - Spindle labels come from one expert, and there is no comparison with a second rater.

### 2.2 Chambon et al. (2018), DOSED: a 1D detector

- 20 s single-channel windows, 8 blocks of conv (kernel 3), BatchNorm, ReLU and max-pool, with
  filters doubling from 4. The head is SSD-style with 1 s default boxes and hard-negative mining.
- Each recording is centred and divided by its own standard deviation.
- Evaluated by event F1 over IoU 0.1–0.9 with 5-fold CV over recordings.
- Learning curves: a couple of recordings were enough on MASS SS2, but not on SSC or WSC. This is
  a warning for our 8 excerpts.

### 2.3 Kaulen et al. (2022), SUMO: a slim 1D U-Net

- 100 Hz, 0.3–30 Hz band-pass, z-scored 115 s N2 segments, three-level U-Net with per-sample
  output smoothed over 0.42 s. Trained on MODA (≈ 24 h, 180 subjects, about 5 raters per segment).
- Warby by-event F1 at IoU 0.2: SUMO 0.82, A7 0.73, mean expert 0.72.
- The intro reports SpindleU-Net at 0.74 and SpindleNet at 0.48 on DREAMS.
- Takeaways for us:
  - A small 1D network beats A7 when it has about 24 h of consensus labels.
  - We have about 2.2 h inside the gold window (8 × 1000 s), so a detector trained from scratch is
    out of reach. Classifying candidates is the realistic task.

### 2.4 Where the repo stands (`notebooks/02_dreams_benchmark`, union gold, pooled)

| Detector | F1 vs union (8 excerpts, 355 events) | F1 vs expert 1 only (8 excerpts) |
|---|---|---|
| Logistic filter on scale-free features and votes | **0.778** | 0.745 |
| A7 | 0.698 | 0.708 |
| Expert 2 vs expert 1 (excerpts 1–6, 253 events) | — | 0.702 |

The union and expert-1 columns use different references, so the filter's 0.778 cannot be set
against the experts' 0.702.

- **Like for like:** both are scored against expert 1 in expert 1's window. The filter and A7 are
  **comparable to experts**, not above them.
- **Two remaining asymmetries:**
  - Expert 2 can only be scored on excerpts 1–6.
  - Expert 2's fixed 1 s marks lower its IoU.
- **What we report:** every model of this project scored against expert 1 alone on excerpts 1–6,
  next to expert 2 vs expert 1 on the same excerpts. We keep the union of both experts as the
  primary gold standard, as in the repo.
- **Noise:** the gold standard has 355 events, so an F1 difference of a few points is within
  noise. "No difference" is a plausible, reportable outcome.

## 3. Options and decisions

### 3.1 Task

| Option | For | Against |
|---|---|---|
| **Classify the existing candidates (chosen)** | identical events for every model; reuses labels, folds and threshold selection; small data | bounded by candidate recall: gold events that no detector proposes stay misses |
| Detect boxes on images (Fraiwan) | end-to-end | far more labels; not comparable to the filter |
| Segment the 1D signal (SUMO) | state of the art | needs about 10× our labels |

Candidates are `build_candidates` on the four primary detectors, restricted to the gold window and
labelled by Warby matching at IoU 0.2, exactly as `build_dataset` does now. Every model outputs
P(spindle) per candidate, and the threshold is chosen inside the training excerpts with
`best_threshold`. Unproposed gold events count as FN for every model.

### 3.2 What each model sees

Principle: A and B get the **same information** and differ only in representation (and, for A,
pretraining).

- **Window:** centred on the candidate, 100 Hz (DREAMS is already resampled), 0.3–30 Hz band-pass.
  - Default length 5 s, matching Fraiwan and long enough for a 2.5 s candidate plus background.
  - Candidates near a window edge are zero-padded.
- **Channels:** the raw trace, the 11–16 Hz trace, and the candidate's extent.
  - The candidate extent is shown because a scorer sees which stretch is being asked about.
- **Amplitude:** fixed in µV, not z-scored.
  - Experts judge absolute amplitude, so this keeps the "as a scorer sees it" premise.
  - The cost is that the model is tied to the montage, so it is not applied to Sleep-EDF (§5).

| Rendering option | For | Against |
|---|---|---|
| **Line plot of raw and sigma traces, stacked, with the candidate shaded (chosen)** | what a scorer sees | throws away sample precision |
| Spectrogram or scalogram image | common in spindle CNNs (RED-CWT) | not how experts look; changes the question |
| Matplotlib figures | familiar | slow and font/DPI dependent for the display sweep |

**Recommendation:**
- Our own NumPy rasteriser renders 224 × 224 grayscale (replicated to 3 channels).
  - Raw trace in the top half at a fixed ±100 µV span; sigma trace in the bottom half at ±40 µV.
  - The spans come from DREAMS' amplitude distribution; values beyond them are clipped like ink at
    the edge.
  - It is deterministic and testable, and fast enough to re-render for §3.6.
- The 1D input is the same three channels as a 3 × 500 array, divided by the same µV spans.

### 3.3 Model A: image CNN

| Option | For | Against |
|---|---|---|
| **Frozen pretrained backbone + logistic head (chosen as primary)** | one forward pass per image; plugs straight into `cross_validate`, so folds and threshold selection are unchanged; low variance on a few hundred positives | features tuned to natural images |
| Fine-tune the last block (chosen as secondary) | adapts to traces | inner-fold threshold selection multiplies training runs; must fit the CPU budget |
| Full fine-tune (Fraiwan) | most flexible | overfits about 300 positives; slow on CPU |
| Train from scratch | no ImageNet prior | needed only as a control (§3.5) |

- **Backbone:** ResNet-18 (torchvision ImageNet weights), which Fraiwan also used.
- MobileNetV3-small is the fallback if CPU time is tight.
- **Augmentation** for the fine-tuned variant: small time shifts and ±10 % gain. There are no
  flips, because time reversal and polarity are not label-preserving for a scorer.

### 3.4 Model B: 1D CNN

- A small DOSED-style stack: 4–5 blocks of conv (kernel 7), BatchNorm, ReLU and max-pool, then
  global average pooling and a linear head. That is about 50 k parameters and trains in seconds per
  fold on CPU.
- It is trained from scratch with the same augmentation, the same folds and the same inner-fold
  threshold.
- Option: pretrain it on the repo's simulator (unlimited labelled spindles), then fine-tune. This
  is an honest 1D answer to ImageNet pretraining. It is secondary, to do only if time allows.

### 3.5 Comparison set and controls

| Model | Isolates |
|---|---|
| Feature filter, as in the repo (scale-free features + detector votes) | the existing baseline |
| Feature filter without votes | the CNNs do not see votes, so this is the like-for-like baseline |
| **A: pretrained image CNN** | the main model |
| A-scratch: same architecture, random init | image representation vs ImageNet pretraining |
| **B: 1D CNN** | same information, signal representation |
| A + votes (stack the CNN probability with the votes in the logistic filter) | whether the image adds to what the detectors already know |

Without A-scratch, "images help" cannot be separated from "pretraining helps".

### 3.6 Display experiment

- Re-render only the **held-out** candidates of each fold, without retraining.
- **Gain:** µV span × {0.5, 0.75, 1, 1.5, 2}.
- **Window:** {3, 5, 10} s.
- Report the flip rate of keep/reject decisions and ΔF1 against the training display.
- For B, apply the equivalent change to its input: the same gain factor, and a longer or shorter
  window, which global pooling allows. The question is whether the image model is more
  display-dependent than the 1D model for the same change.
- Optional third arm: train A with gain augmentation and test whether that makes it
  display-invariant.
- We have no expert scorings at different display settings, so "experts depend on the display" is
  a motivation, not something we test.

### 3.7 Validation and statistics

- Leave-one-excerpt-out on union gold, N2/N3, Warby by-event F1 at IoU 0.2, pooled and per
  excerpt, which is the repo's protocol unchanged.
- **Uncertainty:** ΔF1 between each model pair with a bootstrap that resamples excerpts (and events
  within them), plus a count of the 8 excerpts on which a model wins. The candidates are the same,
  so McNemar on keep/reject decisions is also available.
- **Seeds:** CNN results are averaged over 3 seeds, and the seed spread is reported.
- **Sensitivity:** the IoU sweep and expert 1 alone as gold, reused from the evaluation module.

### 3.8 Interpretability

Grad-CAM on model A for typical hits, false alarms and misses. It is cheap, and it shows whether the
network looks at the shaded spindle, the sigma trace or the background. It is figures only, not a
claim.

## 4. Engineering

- **Package:** `src/spindlebench/vision/` with
  - `render.py` for the rasteriser and the display parameters;
  - `windows.py` for candidate windows and their arrays;
  - `nets.py` for the backbone embedding, the 1D CNN and training;
  - `experiment.py` for the comparison set and the display sweep on top of `ml.cross_validate`;
  - `pipeline.py` for the cached run, and `style.py` for model names and colours on top of `viz`.
- **Pipeline and CLI:** `vision/pipeline.py` and `spindlebench run vision`, with images, embeddings
  and tables cached under `results/vision/` like the other pipelines.
- **Dependencies:** an optional extra `vision = ["torch", "torchvision"]` with CPU wheels.
  - CI keeps installing `dev` only.
  - Rendering and window tests are pure NumPy.
  - Network tests use `pytest.importorskip("torch")` on tiny synthetic inputs.
  - ImageNet weights are downloaded once by torchvision on first use.
- **Notebook:** `notebooks/06_vision.ipynb`, executed with outputs. It shows example renders, the
  comparison table with CIs, the display-sweep curves and Grad-CAM panels.
- **Budget:** CPU only. Before any run expected to take more than about 10 minutes, measure one
  fold and ask first. The fine-tuned variants are the likely ones.

## 5. Risks and limits

| Risk | Mitigation |
|---|---|
| Too few positives for CNNs | frozen embeddings as primary; small 1D net; report seed spread |
| A difference within noise | bootstrap CIs and per-excerpt counts; frame the result as an estimate, not a win |
| Leakage between overlapping windows | split by excerpt only; thresholds chosen inside training excerpts |
| Candidate-recall ceiling | the same for every model; report how many gold events no candidate covers |
| Mixed sampling rates (excerpt 3 at 50 Hz) | everything at 100 Hz after the existing resampling; report per excerpt |
| Fixed µV scale does not transfer to Fpz-Cz (Sleep-EDF) | no Sleep-EDF application |
| DREAMS only: 8 excerpts from patients, two raters, no external test set | stated as a limitation; every result is within-DREAMS, leave-one-excerpt-out |

## 6. Future work

- **External test on MASS SS2.** Fraiwan's spindle source, with C3 and one expert, would test
  whether the models transfer beyond DREAMS. Access to the signals requires an IRB approval we do
  not have, so it is not part of this project.
- **Sleep-EDF.** Applying the image model to Sleep-EDF would need a display scale calibrated to
  Fpz-Cz amplitudes and labelled spindles on that montage, which we do not have.

## References

- Chambon S, Thorey V, Arnal PJ, Mignot E, Gramfort A (2018). DOSED: a deep learning approach to
  detect multiple sleep micro-events in EEG signal. arXiv:1812.04079 (*J Neurosci Methods* 2019).
- Fraiwan MA (2024). Detection and location of EEG events using deep learning visual inspection.
  *PLOS ONE* 19(12):e0312763.
- He K, Zhang X, Ren S, Sun J (2016). Deep residual learning for image recognition. *CVPR*.
- Kaulen L, Schwabedal JTC, Schneider J, Ritter P, Bialonski S (2022). Advanced sleep spindle
  identification with neural networks. *Sci Rep* 12:7686.
- Selvaraju RR, et al. (2017). Grad-CAM: visual explanations from deep networks via gradient-based
  localization. *ICCV*.
- Warby SC, et al. (2014). Sleep-spindle detection: crowdsourcing and evaluating performance of
  experts, non-experts and automated methods. *Nat Methods* 11(4):385–392.

## Decisions

Logged while working without review; each entry gives the decision and its reason.

1. **§2.1 rewritten from the full paper.** It drops the criticism about split units: the paper
   reports 5-fold CV and a test on unseen subjects. It keeps the criticisms that still hold:
   images only with events, no baseline on the same data, no display-scale reporting.
2. **The expert comparison uses expert 1 on excerpts 1–6.** Expert 2 vs expert 1 exists only
   there, so this is the strictest like-for-like reference.
3. **Candidates are reused from `spindlebench run dreams`**, not rebuilt. Every model then judges
   the exact rows the repo filter judged. This was checked: my cross-validation loop reproduces
   the repo filter's probabilities exactly (largest difference 0.0).
4. **The protocol is mirrored, not imported.** `ml.cross_validate` accepts only the repo's model
   names, so `vision.experiment.cross_validate_estimator` repeats its loop for any scikit-learn
   estimator. It reuses `out_of_fold` and `best_threshold` unchanged.
5. **"A-scratch" is a frozen, randomly initialised ResNet-18 with the same logistic head**, over 3
   initialisation seeds. Against model A, only the weights differ, so the contrast isolates
   ImageNet pretraining. Training a ResNet-18 from scratch on 428 images would cost more than
   fine-tuning (see 12) and would mostly measure overfitting.
6. **The 1D CNN has 4 conv blocks (16–64 filters, kernel 7), about 45 k parameters.** It is trained
   40 epochs with AdamW (lr 1e-3, weight decay 1e-4), batch 32, BCE with positive-class weight.
   Augmentation is time shifts of ±0.25 s and gain of 0.9–1.1, as §3.3 specifies. There is no
   early stopping, since there is no data to spare for a validation split. Epochs and learning
   rate were set once, before seeing any result.
7. **1D input = the image's information.** Traces are divided by the same µV spans as the image
   (±100 µV broad, ±40 µV sigma) and clipped at ±1, so both models see the same clipped amplitude.
   The candidate extent is the third channel.
8. **"A + votes" is one logistic on the 512 embedding features plus the 4 votes and the vote
   count.** It is not a stacked model: stacking would need a second level of inner folds to stay
   honest.
9. **The bootstrap resamples excerpts, then candidates within excerpts (2,000 draws).** F1 there
   comes from candidate labels. For the unperturbed models it equals the re-matched Warby F1 of
   the leaderboard (checked on model A: 0.757 both ways).
10. **The display experiment covers model A and the three 1D-CNN seeds.** Window length is changed
    by re-cutting windows. The image keeps 224 px, so a longer window compresses time, as on a
    scoring screen; the 1D network takes the longer input through its global pooling.
11. **No CLI subcommand.** `spindlebench run vision` would require editing Axel's `cli.py`. The
    entry point is `python -m spindlebench.vision [comparison|statistics|display|gradcam]`; the
    three lines `cli.py` would need are listed in the status file. Superseded by decision 20.
12. **Fine-tuning ResNet-18's last block was skipped.** It used cached layer-3 features, no
    augmentation and 20 epochs, and one fit took 170 s. One fold with its 3 inner fits took about
    11 min, over the 5-min limit; all 8 folds would take about 91 min.
13. **A small image CNN trained from scratch (the 2D twin of the 1D CNN) was skipped.** It would
    have been the cleanest image-vs-1D contrast without pretraining. It costs about 64 s per fit,
    so about 34 min per seed and about 100 min for 3 seeds, over the 30-min limit. The code is in
    place (`python -m spindlebench.vision comparison --image-cnn`).
14. **Grad-CAM is computed in closed form.** Model A's head is linear on globally pooled layer-4
    maps, so Grad-CAM equals ReLU(Σ w_k/σ_k · A_k). The maps are 7 × 7 upsampled to 224 px, so
    "inside the candidate" is resolved only to about 32 px (0.7 s).
15. **Sensitivity analysis: regularisation chosen inside the training excerpts.**
    - The plain 512-feature logistic was overconfident: model A's thresholds sat at 0.02, the
      floor of the repo's threshold grid.
    - The `_cv` twins pick the L2 strength (10⁻⁴ … 10) by 5-fold CV on the training rows only.
    - Thresholds move to 0.13–0.33 and F1 barely changes (model A 0.757 → 0.752; filter without
      votes 0.789 → 0.795). The conclusions do not depend on this choice.
    - The `_cv` twins are reported as a sensitivity analysis, not as the primary models.
16. **README:** one paragraph on how to run the comparison and a row for notebook 06, as Axel's PRs
    do for theirs. README is documentation, not a module, so this is within the "import only"
    rule.
17. **448-px re-run.** At 224 px a 13 Hz spindle cycle spans about 3.4 px, so the image barely
    resolves the oscillation. The image models were re-run at 448 px (about 6.9 px per cycle) with
    the same frozen ResNet-18 and logistic head.
    - It made things worse: model A fell from 0.757 to 0.714 (ΔF1 −0.043, CI −0.079 to −0.006).
    - The pretrained network no longer beats random weights at 448 px (ΔF1 −0.023 to −0.002).
    - Line weight is not the cause: 4-px lines at 448 px gave 0.709.
    - The likely reason is that frozen ImageNet filters are tuned to the scale of objects at
      224 px. Using the extra detail would need fine-tuning, which costs about 4× the 224-px
      estimate (decision 12) and is out of reach on CPU.
    - 224 px stays the primary display, and 448 px is reported as a sensitivity analysis.
18. **Rendering layout: no blank band, and a tight crop.** Reviewing the Grad-CAM maps, Omer saw
    much of the evidence in the blank band between the two traces. Measured on all 428
    candidates, the share of evidence within 16 px of a trace is 0.70–0.83 of what a flat map
    would give, so the maps do avoid the traces. Three renderings were tried with the same
    frozen ResNet-18 and logistic head:
    - `channels`: each trace gets the full height in its own colour channel (broad red, sigma
      green, candidate shading blue), so there is no blank band.
    - `crop`: a 3 s window instead of 5 s. Candidates last 0.3–1.8 s (median 0.7 s), so a fixed
      3 s keeps every candidate whole with about a second each side, at one time scale for all.
    - `channels_crop`: both.

    | Layout | Model A F1 (union) | vs stacked (ΔF1, 95 % CI) | Evidence near traces vs chance |
    |---|---|---|---|
    | stacked (primary) | 0.757 | — | 0.70–0.83 |
    | channels | 0.707 | −0.050 (−0.099 to −0.010) | 0.98–1.09 |
    | crop | 0.717 | −0.040 (−0.082 to 0.001) | 0.67–0.75 |
    | channels_crop | 0.750 | −0.007 (−0.036 to 0.018) | 0.78–0.99 |

    - The channels layout moves the evidence onto the traces and onto the candidate (evidence
      on the candidate is 1.06–1.29 × its width for TP, FP and FN, against 0.62–0.71 when
      stacked), but F1 falls.
    - No layout beats the stacked one, and every layout stays below the filter without votes.
    - With `channels_crop`, ImageNet weights beat random ones again (+0.017 to +0.032, 6 of 8
      excerpts); with `channels` or `crop` alone they do not.
    - Where the maps look does not change the answer: the frozen features do not extract more
      from the traces when made to look at them. The stacked layout stays primary; the others
      are reported as a sensitivity analysis. The near-trace share is coarse, since a layer-4
      cell is 32 px and the 16-px band around the traces covers about half the image.
19. **Tight scale and one image per trace.** The ±100 / ±40 µV spans are wide for DREAMS: a
    window's largest broad deflection is about 60 µV (median) and its largest sigma deflection
    about 20 µV, so each trace used only the middle of its panel. Omer chose a tighter display
    (±60 / ±20 µV) with each trace as its own image, read by the network one at a time.
    - `tight`: the stacked image at ±60 / ±20 µV. `split`: its two panels as two 112 × 224 images,
      each embedded on its own and the two 512-feature vectors concatenated, so traces never
      overlap. `channels_tight`: the channels layout at the tight scale, for the other reading
      of "separate channels". `split_unshaded`: `split` without the candidate shading.
    - The shading marks where the detectors found the candidate, not the expert label; 142 of
      the 428 shaded candidates are not spindles. It was removed in `split_unshaded` to check
      that it is not a shortcut.

    | Layout | Model A F1 (union) | vs stacked (ΔF1, 95 % CI) | vs random weights |
    |---|---|---|---|
    | stacked (primary) | 0.757 | — | +0.028 to +0.046 |
    | tight | 0.711 | −0.046 (−0.085 to −0.009) | −0.011 to +0.015 |
    | split | 0.726 | −0.031 (−0.067 to 0.000) | −0.003 to +0.006 |
    | split_unshaded | 0.722 | −0.035 (−0.072 to −0.004) | −0.007 to +0.009 |
    | channels_tight | 0.699 | −0.058 (−0.119 to −0.011) | −0.033 to −0.014 |

    - Grad-CAM now puts the evidence on the candidate: 1.4–1.5 × its share of the width for
      true positives, against 0.7 in the stacked layout. With the tight scale the traces cover
      most of the image, so the near-trace ratio (about 1.0) no longer says much.
    - The shading is not a shortcut: without it F1 is the same (0.722 vs 0.726).
    - No layout beats the stacked one, and with every tighter display ImageNet weights stop
      beating random ones. One explanation, not tested: clipping at ±60 / ±20 µV hides the
      large deflections (K-complexes, artefacts) that help reject false candidates, which the
      wide stacked display still shows.
    - The stacked layout stays primary; every other layout is reported as a sensitivity
      analysis, and the answer to the research question is the same in all of them.
20. **Integration with the rest of the package**, asked for by Axel after the PR was opened.
    - `spindlebench run vision` runs the comparison, statistics, display sweep and Grad-CAM, and
      `spindlebench run` ends with it. Without torch or torchvision, `run vision` exits with a
      message naming the `vision` extra and `run all` skips it with a warning.
    - There is no `--force`: the CLI already has `--refresh`, which here drops the cached
      embeddings and predictions. `--workers` does not apply.
    - `python -m spindlebench.vision` stays for single steps and the optional image CNN.
    - Model names and colours live in `vision/style.py`. The feature filter now carries the same
      name and colour as in the other notebooks ("ML filter").
