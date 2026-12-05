# VeritasAI: A Compute-Accounted, Calibrated Tri-Stream Detector for Deepfake Videos on One Shared Lightweight Encoder

Bhoomi Bankapur, Sneha Shettar, Soumya Patil, Subham Mishra · Guide: Amit Kachavimath
`<DEPARTMENT>`, `<INSTITUTION>`, `<CITY, COUNTRY>` · `<CONTACT E-MAIL>`

> **Draft status (2026-12-05).** Every number in this draft is measured. Detection results exist for
> **WildDeepfake** [WDF] (in-domain, official test split). The planned FaceForensics++ benchmark and the
> Celeb-DF v2 cross-dataset test are still pending dataset access, so the cross-dataset half of the
> hypothesis is untested. Raw data: `results/`. Registry: `docs/EXPERIMENT_REGISTRY.md`.

## Abstract
Multi-evidence deepfake video detectors combine appearance, motion and structural cues, but often
pay for each cue with a separate deep encoder and an optical-flow network. We present VeritasAI, a
detector that derives three evidence streams from **one** shared ImageNet-pretrained EfficientNet-B0:
per-frame appearance features, temporal differences of those same features, and an azimuthally
averaged FFT log-spectrum of each tracked face crop. A gated fusion head, trained with modality
dropout and auxiliary per-stream losses, produces a single score. A validation-fitted Platt calibrator,
decision threshold and abstention band turn that score into one of seven reported result states. On a
4-thread CPU, the full detector has 4.61 M parameters and needs 6.16 GMACs per 16-frame video,
against 29.28 M and 67.65 GMACs for a ResNeXt50-BiLSTM baseline (11.0× fewer multiply-accumulates).
Its mean network latency is 212 ms against 734 ms (3.45×, mean over three repeated runs). The
frequency stream adds 19.5 ms per video. On the in-the-wild WildDeepfake benchmark (official test
split, three seeds), every EfficientNet-B0 head clearly outperformed the reproduced ResNeXt50-LSTM
baseline (test ROC-AUC 0.79–0.81 against 0.72). The tri-stream fusion, however, did not improve on simple
averaging of per-frame probabilities (0.789 ± 0.015 against 0.806 ± 0.001 after cross-validated
selection). The frequency stream alone was close to chance, and the gate weighted appearance most.
At a 10 % target selective risk, the deployed model abstains on most test videos. On FaceForensics++ c23
with frozen features every model was weak (test AUC 0.61–0.70). There the tri-stream model was one point
above frame averaging and four above the baseline, and the lightest backbones (ShuffleNetV2, MobileNetV3-Small)
did best. Transfer to the 518 Celeb-DF v2 test videos depended on the training set. FF++-trained B0 and
ResNeXt50 models were close to chance (0.51–0.60). WildDeepfake-trained temporal models transferred much better
than frame averaging: tri-stream 0.741 against 0.654, a paired difference of +0.086 (95 % CI 0.042–0.131).
Static INT8 quantisation and an optical-flow stream were measured and rejected. The system is deployed as a
privacy-preserving web application that refuses to report a result without a validated checkpoint.

**Index Terms**: deepfake detection, video forensics, efficient neural networks, multi-stream fusion, calibration, selective classification.

## I. Introduction
Face-manipulation methods such as face swapping and facial reenactment have become accessible
enough that detection now needs to run cheaply and be trustworthy, not only accurate [FFPP], [CDF].
Video-level detectors that combine several kinds of evidence report strong in-dataset accuracy. The
closest work in our survey, Fuzzy-DFD [S8], fuses RGB, optical-flow and edge evidence and reports
99 % accuracy on FaceForensics++ and 93 % on Celeb-DF v2 (abstract-level claims). It uses three
separate ResNet-50 encoders plus a SEA-RAFT optical-flow network. Our survey of eleven recent papers
[S1]–[S11] shows four recurring gaps: (G1) compute is rarely reported for multi-evidence video
detectors, (G2) identity-safe and cross-dataset protocols are uncommon, (G3) the contribution of
individual streams is seldom validated, and (G4) none of the surveyed abstracts address calibration
or abstention.

VeritasAI tests the following **hypothesis**: a tri-stream detector whose streams all come from one
shared lightweight frozen encoder can be competitive with heavier spatio-temporal detectors, and
generalise better across datasets, at a fraction of their compute. This draft contributes:

1. A tri-stream design in which motion and frequency evidence cost one feature subtraction and one FFT
   per frame, with four fusion variants (concat, equal, learned, gated) sharing one code path for
   controlled ablation.
2. A compute account (parameters, GMACs, CPU latency with dispersion over repeated runs,
   preprocessing stages, ONNX Runtime and INT8 deployment) against the ResNeXt50-BiLSTM baseline from
   the project's first phase.
3. A pre-registered, leakage-safe evaluation protocol: validation-only selection, calibration,
   threshold and abstention; three seeds; cross-dataset testing.
4. A deployed application whose output is a calibrated, abstaining decision with explicit
   limitations, rather than a binary verdict.

5. An in-the-wild evaluation on WildDeepfake [WDF], including a negative result for the fusion design,
   ablations, a disclosed post-hoc revision of the selection protocol, and robustness tests.

We do not claim state-of-the-art accuracy. On WildDeepfake the efficiency claim holds against the
Phase-1 baseline but the multi-stream claim does not (Section V-B). The cross-dataset claim awaits
FaceForensics++ and Celeb-DF v2 access.

## II. Related Work
**Benchmarks.** FaceForensics++ [FFPP] provides 1,000 YouTube sources manipulated by Deepfakes,
Face2Face, FaceSwap and NeuralTextures at three compression levels, with official pair splits.
Celeb-DF v2 [CDF] offers higher-quality swaps and an official 518-video test list. DFDC [DFDC]
provides a large, diverse corpus. WildDeepfake [WDF] collects 707 deepfake and real videos from the internet, with
7,314 face sequences and an official split by source video. Its authors describe it as more challenging than
laboratory-generated benchmarks.

**Spatio-temporal detectors.** CNN-RNN pipelines [GUERA] encode frames with a CNN and aggregate them
with an LSTM, as our Phase-1 ResNeXt50-LSTM baseline did [RESNEXT]. Attention-based [MAT] and
lip-motion [LIPS] detectors improve generalisation at higher cost. In the survey, S8 and S11 combine
several evidence types with fuzzy and attention fusion respectively.

**Frequency evidence.** Up-sampling leaves spectral artefacts [DURALL], and frequency-domain features
help detect GAN imagery [FRANK] and face forgeries [F3NET]. We use the cheapest form, a radial
log-spectrum profile.

**Efficient backbones.** EfficientNet [EFFNET], MobileNetV3 [MBV3] and ShuffleNetV2 [SHUFFLE] trade
accuracy for compute. ShuffleNetV2 notes that FLOPs are only an indirect proxy for latency, which our
measurements confirm. S2 and S5 use EfficientNet and ShuffleNet features for face-image forgery.

**Balanced multi-stream learning.** Multi-branch models can suffer modality laziness [S10] or
imbalance [OGM]. Auxiliary losses [MTL] and modality dropout counteract them.

**Reliability.** Modern networks are often miscalibrated [GUO]. Platt scaling [PLATT] and selective
classification [GEIF] provide calibrated probabilities and principled abstention.

## III. Method
### A. Face track
Sixteen frames are sampled uniformly over the video. Faces are detected with YuNet [YUNET] (SHA-256
pinned model; OpenCV Haar fallback, recorded per video) on frames down-scaled to 480 px width. The most
prominent face is associated across frames by IoU, re-acquired after three misses, smoothed with an
exponential moving average (α = 0.6), expanded by a margin of 1.3 and resized to 224 × 224. Frames
without a usable face (score < 0.6, or shorter side < 40 px) are marked in a binary mask m_t, and
masked frames are excluded by every temporal encoder. Crops pass through the same JPEG (q = 95) round
trip at training and inference time, so real and fake videos share identical compression processing.

### B. Shared encoder and the three streams
A frozen ImageNet-pretrained EfficientNet-B0 maps each crop x_t to f_t ∈ ℝ^1280. Features are
computed once and cached.

* **Appearance:** the sequence (f_1, …, f_T).
* **Temporal differences:** d_t = f_t − f_{t−1}, with d_1 = 0 and d_t = 0 when m_t or m_{t−1} is 0.
  This is a cue for temporal incoherence. It is not optical flow and we do not claim equivalence.
* **Frequency:** for each crop, the grey-level image is mean-centred, its 2-D FFT magnitude is
  log-compressed (log(1 + |F|)), averaged in 64 radial bins and z-normalised per frame, which removes
  global brightness and contrast. Four optional band descriptors (high-frequency energy share,
  log mid/low and high/mid energy ratios, spectral slope) can be appended.

### C. Fusion head
Appearance and difference sequences are encoded by masked bidirectional GRUs (64 units per direction, 128 output). The
frequency sequence uses a masked temporal convolutional encoder (64 channels). Each encoding is
projected to z_s ∈ ℝ^128, s ∈ {a, m, f}. The fused representation is h = Σ_s w_s z_s, where:

* *gated* (default): w = softmax(g([z_a; z_m; z_f])) with a two-layer MLP g, per video;
* *learned*: w = softmax(θ), with θ ∈ ℝ^3 shared by all videos;
* *equal*: w_s = 1/3;
* *concat*: h = [z_a; z_m; z_f] (no explicit weights).

A dropout + linear classifier maps h to a logit. During training, *modality dropout* hides one
randomly chosen stream for 20 % of samples (its gate logit is set to −10^4), and *auxiliary* linear
heads on each z_s are trained with weight 0.3:

L = BCE(ŷ, y) + 0.3 · Σ_s BCE(ŷ_s, y).

Gate weights w are reported per video as the model's *weighting* of the streams. They are not causal
explanations, and their meaning is checked by stream ablations and per-stream AUC.

### D. Calibration and decision
On the validation split only, we fit Platt scaling p = σ(a·z + b) (L2-regularised), choose the
threshold t by Youden's J, and choose the smallest band b such that validation selective risk
(error among non-abstained videos with |p − t| ≥ b) is at most 10 %. At inference:
face ratio < 0.5 → *Insufficient Facial Evidence*; |p − t| < b → *Inconclusive*; otherwise
*Likely Manipulated* if p ≥ t, else *Likely Authentic*. Three further states (*Unsupported Video*,
*Model Unavailable*, *Analysis Failed*) never carry a score. A confidence value is displayed only for
calibrated checkpoints.

## IV. Experimental Protocol
**Data actually used.** Three datasets were used; DFDC could not be obtained. **WildDeepfake** [WDF]
has 707 internet videos and
7,314 face sequences (3,805 real, 3,509 fake), distributed by the authors with an official train/test
split by source video and already cropped to 224 × 224 faces. We take one sequence as one sample,
sample 16 frames uniformly across it, and apply the same JPEG q95 round trip as for videos. Validation
is a 15 % slice of the official training split, grouped by source video (5,520 / 988 / 806 sequences
from 507 / 85 / 115 source videos; no source video crosses splits). Every archive was checked against
its published SHA-256. YuNet boxes cover 0.97 of the provided crop side, so the crops correspond to a
crop margin of 1.0, and the deployed pipeline re-crops uploaded videos with YuNet at that margin.

**FaceForensics++ c23** [FFPP] (original and Deepfakes, Face2Face, FaceSwap, NeuralTextures; 5,000 videos
downloaded with the official script) uses the official pair split (360/70/70 pairs). Fakes are capped at
1:1 per split (method-stratified), giving 1,440/280/280 train/validation/test videos from 360/70/70
identity groups, with no duplicate files, corrupt videos or identity leaks. **Celeb-DF v2** [CDF] contributes only its 518
official test videos (178 real, 340 fake, 75 identity groups) and is never used for any choice. FF++ and
Celeb-DF faces come from YuNet tracks (16 frames, margin 1.3); for WildDeepfake-trained models Celeb-DF faces
are re-extracted at their margin of 1.0. The FF++ runs use the experiment configurations exactly as committed
before the data were obtained. Union-find over identities and file hashes groups all splits, and
preparation aborts on any leak.

**Approaches.** (A) frame-level classifier on frozen features with mean-probability, mean-logit and
max aggregation; (B) frozen backbone + temporal head {mean, max, LSTM, GRU, TCN, attention} over six
backbones; (C) the tri-stream head with fusion and stream ablations; (D) selective fine-tuning of the
last 2–3 backbone stages.

**Training.** AdamW (lr 2·10⁻³, weight decay 10⁻²), one-cycle schedule, batch 64, up to 40 epochs,
early stopping on validation AUC (patience 8), gradient clipping 1.0, class-weighted BCE,
feature-space augmentation (15 % frame dropout with hold-last-frame, 5 % Gaussian feature noise).
Seeds 42, 43 and 44. The deployed seed is the one with the best validation AUC.

**Revised selection protocol (EXP-WDF-CV, post hoc).** After the first WildDeepfake test evaluation
showed that single-split selection did not transfer (Section V-B), we pre-registered and ran one
revision, which is reported alongside the original. Epochs, hidden size and weight decay are chosen by
5-fold cross-validation on the training split only, grouped by source video. Candidates train for a
fixed number of epochs with no early stopping, and within 0.005 of the best mean CV AUC the cheapest
candidate is chosen. Each approach is then retrained on the full training split. The deployed seed
(42) is fixed in advance. Validation is used only for calibration, the threshold and the band, and test
is evaluated once. No further revision was run on this test set.

**Metrics.** ROC-AUC with a 95 % video-level bootstrap CI, PR-AUC, EER, accuracy, balanced accuracy,
precision, recall, specificity and F1 at the validation threshold, ECE (15 bins), Brier score, and
coverage with selective risk at the validation band. Results are reported as mean ± std over seeds.

**Model selection rule.** Among configurations whose validation AUC (under EXP-WDF-CV: mean CV AUC)
is within 0.01 of the best, we deploy the one with the lowest CPU latency. Test and cross-dataset sets are evaluated once, after
every choice is frozen. Cross-dataset AUC is never used for selection.

**Compute.** Parameters, GMACs (PyTorch FlopCounter FLOPs / 2) and CPU latency for one 16 × 3 × 224 × 224
video on an Intel Xeon @ 2.30 GHz with 4 threads (PyTorch 2.15, ONNX Runtime 1.29): 3 warm-up
runs, then 20–40 timed runs. We report mean, standard deviation, p50 and p95, and repeat each suite
three times to quantify between-run variance.

## V. Results
### A. Computational cost (measured)

**Table I. Backbone cost per 16-frame video** (BENCH-001; latency also shown as the mean and range over three repeats, BENCH-005).

| Backbone | Params (M) | GMACs | Latency, run 1 (ms, mean ± std) | Mean of 3 repeats (range) |
|---|---|---|---|---|
| MobileNetV3-Small | 0.93 | 0.88 | 36.7 ± 1.8 | 35.1 (30.2–38.1) |
| ShuffleNetV2 ×1.0 | 1.25 | 2.30 | 45.9 ± 8.5 | 49.8 (44.7–56.7) |
| MobileNetV3-Large | 2.97 | 3.43 | 103.7 ± 8.7 | 108.1 (100.4–120.2) |
| **EfficientNet-B0** | **4.01** | **6.15** | 179.4 ± 8.1 | 202.6 (172.6–222.7) |
| EfficientNet-B4 | 17.55 | 24.03 | 543.0 ± 24.5 | 559.7 (530.0–584.1) |
| ResNeXt50-32×4d | 22.98 | 67.65 | 511.3 ± 54.4 | 563.0 (466.5–643.1) |

**Table II. Complete detectors** (BENCH-002 / BENCH-005).

| Detector | Params (M) | GMACs | Head-only (ms) | Mean of 3 repeats (range), ms |
|---|---|---|---|---|
| ResNeXt50 + 2-layer BiLSTM (Phase-1 baseline) | 29.28 | 67.65 | 2.62 | 733.9 (725.7–741.7) |
| EfficientNet-B0 + BiGRU (B) | 4.25 | 6.16 | 0.50 | 217.7 (209.0–233.9) |
| **EfficientNet-B0 tri-stream, gated (C)** | **4.61** | **6.16** | 1.44 | **212.5 (209.1–216.2)** |
| MobileNetV3-L tri-stream, gated (C, light) | 3.49 | 3.43 | 1.41 | 109.1 (100.5–114.6) |

The tri-stream head adds 0.60 M parameters and under 0.01 GMACs to the shared backbone. Compared with
the Phase-1 architecture, the proposed detector has 6.4× fewer parameters and 11.0× fewer MACs, and
is 3.45× faster on average (per-run ratios 3.36, 3.51, 3.49). The latency gain is much smaller than
the MAC reduction: EfficientNet's depthwise convolutions are memory-bound on CPU, and EfficientNet-B4
is slower than ResNeXt50 despite 2.8× fewer MACs. This supports reporting measured latency rather
than FLOPs alone [SHUFFLE]. Between-run variation reached 31 % for individual backbones on this
shared virtual machine, so differences smaller than about 30 % between single runs are not interpreted.

**Preprocessing (BENCH-006).** Per 16-frame video: JPEG round trip 16.6 ± 0.3 ms; frequency profile
19.5 ± 1.8 ms (23.4 ± 0.7 ms with band descriptors); decoding plus YuNet detection on a 640 × 360
synthetic video without faces, 193.4 ± 23.3 ms. The frequency stream is therefore about 10 % of the
network's latency. An initial implementation cost about twice as much before we moved it to a
single-precision multi-threaded FFT. Decoding and detection cost as much as the network itself, so
end-to-end latency will be reported separately once real face videos are available.

**Deployment runtimes (BENCH-003).** ONNX Runtime fp32 ran the tri-stream model in 60.4 ± 7.1 ms
against 132.1 ± 16.7 ms for PyTorch eager in the same session, with a maximum logit difference of
3.7·10⁻⁹. Dynamic INT8 quantisation shrank the model from 18.4 MB to 5.4 MB but was 7× slower
(950 ms) on this CPU, a negative result. It is not deployed.

**Further deployment optimisations (EXP-Q1, BENCH-008, EXP-OF1).** We then quantised the trained
backbone with *static* (calibrated) INT8, calibrating on validation frames only. The fully quantised model was
13 % faster (45.3 against 52.3 ms for 16 frames) but its test AUC fell from 0.808 to 0.484. The variant that was
best on validation (percentile calibration, convolutions only) kept 0.659 test AUC but was 2.6× slower, so INT8 is
not deployed. An optical-flow motion stream costs 4.2–115 ms per 16 frame pairs with OpenCV DIS or Farnebäck, and
581–1,024 ms (52.7–140.6 GMACs) with RAFT-small, before any flow encoder. Our feature-difference stream costs 0.01 ms.

### B. Detection performance on WildDeepfake (measured)
All rows: frozen ImageNet backbone, cached features, CPU training, official WildDeepfake test split
(806 sequences, 396 real / 410 fake), mean ± std over seeds 42–44. Coverage is the share of test videos
outside the validation-fitted inconclusive band (deployed seed).

**Table III. Main comparison.** Original protocol (EXP-W1/W2: early stopping and seed choice on
validation) and revised protocol (EXP-W4: grouped 5-fold CV on the training split).

| Approach | Backbone / head | Protocol | Val / CV AUC | Test AUC | Test EER | Test ECE | Coverage | GMACs |
|---|---|---|---|---|---|---|---|---|
| B | ResNeXt50 / LSTM (Phase-1 baseline) | original | 0.805 | 0.717 ± 0.015 | 0.342 | 0.083 | 25.8 % | 67.66 |
| A | B0 / frame probability mean | original | 0.807 | 0.806 ± 0.007 | 0.267 | 0.123 | 9.6 % | 6.15 |
| A | B0 / frame logit mean | original | 0.811 | 0.799 ± 0.004 | 0.281 | 0.122 | 13.4 % | 6.15 |
| B | B0 / GRU | original | 0.836 | 0.769 ± 0.031 | 0.297 | 0.132 | 16.1 % | 6.16 |
| C | B0 / tri-stream gated | original | 0.842 | 0.776 ± 0.004 | 0.290 | 0.117 | 39.6 % | 6.16 |
| A | B0 / frame probability mean (**deployed**) | CV | 0.791 | **0.806 ± 0.001** | 0.266 | 0.122 | 7.6 % | 6.15 |
| B | B0 / GRU | CV | 0.786 | 0.792 ± 0.005 | 0.276 | 0.098 | 20.5 % | 6.16 |
| C | B0 / tri-stream gated | CV | 0.790 | 0.789 ± 0.015 | 0.278 | 0.113 | 21.1 % | 6.16 |

Test AUC of the deployed seed with a 95 % bootstrap CI: A 0.808 [0.779, 0.837], B 0.798 [0.762, 0.827],
C 0.769 [0.733, 0.800].

**Table IV. Ablations of the tri-stream model (original protocol, analysis only), test AUC.**

| Streams | Test AUC | Fusion / training variant | Test AUC |
|---|---|---|---|
| appearance (a) | 0.770 ± 0.006 | gated (pre-registered) | 0.776 ± 0.004 |
| motion (m) | 0.724 ± 0.012 | concat | 0.792 ± 0.007 |
| frequency (f) | 0.572 ± 0.003 | equal | 0.800 ± 0.018 |
| a + m | 0.793 ± 0.010 | learned | 0.794 ± 0.019 |
| a + f | 0.780 ± 0.012 | no modality dropout | 0.752 ± 0.031 |
| m + f | 0.777 ± 0.016 | no auxiliary loss | 0.774 ± 0.017 |
| a + m + f | 0.776 ± 0.004 | 8 instead of 16 frames | 0.765 ± 0.021 |

**Table V. Calibration and abstention (deployed seed, revised protocol).** Test ECE after Platt
scaling: A 0.122, B 0.098, C 0.113. With the band fitted for a 10 % validation selective risk, the
models decide 7.6 % (A), 20.5 % (B) and 21.1 % (C) of test videos, with selective risk 8.2 %, 10.9 %
and 15.9 % on the decided videos. Replacing Platt by temperature scaling lowered the tri-stream test ECE
to 0.085 ± 0.043 (Table IV protocol).

**Model choice.** All three CV AUCs lie within 0.01 (A 0.791, C 0.790, B 0.786), so the rule chooses
by latency. In an interleaved benchmark of the trained checkpoints (BENCH-007, network only), the
latencies were A 181, B 185, C 189 and baseline 587 ms; the A–B–C differences are within run-to-run
noise but follow from construction. The deployed model is A.

**Table VI. Robustness of the deployed model** (cv-A, seed 42; perturbations applied identically to real
and fake test face crops before the JPEG round trip; calibration and threshold frozen;
`results/robustness_wdf_cv-A.json`).

| Perturbation | Level | Test AUC | Accuracy | EER | ECE |
|---|---|---|---|---|---|
| none | – | 0.807 | 0.723 | 0.269 | 0.121 |
| JPEG quality | 70 / 50 / 30 | 0.795 / 0.782 / 0.765 | 0.706 / 0.682 / 0.658 | 0.275 / 0.294 / 0.314 | 0.123 / 0.139 / 0.156 |
| Gaussian blur σ | 1 / 2 | 0.786 / 0.740 | 0.690 / 0.630 | 0.278 / 0.326 | 0.147 / 0.188 |
| Downscale factor | 2 / 4 | 0.785 / 0.752 | 0.691 / 0.646 | 0.279 / 0.318 | 0.140 / 0.173 |
| Brightness | −40 / +40 | 0.800 / 0.796 | 0.720 / 0.711 | 0.277 / 0.272 | 0.132 / 0.112 |
| Dropped frames | 25 % / 50 % | 0.803 / 0.798 | 0.708 / 0.713 | 0.278 / 0.274 | 0.123 / 0.126 |

Accuracy degrades gradually rather than collapsing. Blur and 4× downscaling hurt most (−5 to −7 AUC points),
and calibration degrades with them (ECE up to 0.19), so the validation-fitted band is less reliable on
degraded video. The clean value (0.807) differs slightly from Table III (0.808) because this evaluation
re-applies the inference JPEG round trip to the already JPEG-coded test strips.

### C. Detection performance on FaceForensics++ c23 (measured)
Frozen ImageNet features, 3 seeds; selection, calibration, threshold and band on FF++ validation (280 videos);
FF++ test (280, 1:1) and Celeb-DF evaluated once per run. Per-method AUC: the 35 test fakes of one method
against all 140 test reals.

**Table VII. FF++ c23 main results.**

| Model | GMACs | Val AUC | Test AUC | DF / F2F / FS / NT |
|---|---|---|---|---|
| ResNeXt50 + LSTM (Phase-1 baseline) | 67.65 | 0.621 | 0.627 ± 0.008 | 0.72 / 0.56 / 0.60 / 0.64 |
| B0 frame-probability mean (A) | 6.15 | 0.651 | 0.658 ± 0.007 | 0.79 / 0.60 / 0.61 / 0.64 |
| B0 tri-stream, gated (C, pre-registered) | 6.16 | 0.717 | 0.669 ± 0.017 | 0.75 / 0.63 / 0.70 / 0.60 |
| B0 tri-stream, motion = both | 6.16 | 0.725 | 0.685 ± 0.033 | 0.83 / 0.66 / 0.71 / 0.55 |
| ShuffleNetV2 + mean (top-3 of grid) | 2.30 | 0.741 | **0.700 ± 0.002** | – |
| ShuffleNetV2 + max (top-3 of grid) | 2.30 | 0.740 | 0.689 ± 0.007 | – |
| MobileNetV3-S + attention (top-3 of grid) | 0.88 | 0.741 | 0.642 ± 0.006 | – |

In the 30-run backbone × temporal-head grid (selection by validation only), validation AUC ranged from
0.590–0.651 for ResNeXt50, 0.683–0.713 for B0, and up to 0.741 for ShuffleNetV2 and MobileNetV3-Small.
Tri-stream ablations (test AUC, mean over 3 seeds): appearance 0.681, motion 0.650, frequency 0.521 (near
chance, collapsed to near-constant scores), a+m 0.684, a+f 0.682, m+f 0.689, all three 0.669; fusion concat
0.677, equal 0.670, learned 0.672 (best validation AUC, 0.744); without the auxiliary loss 0.638, without
modality dropout 0.685; 5, 8, 10 and 16 frames 0.591, 0.588, 0.677 and 0.669. Validation AUC exceeded test
AUC by 3–7 points for the fusion heads.

### D. Cross-dataset generalisation to Celeb-DF v2 (measured)
All models frozen; calibration, threshold and band from their own validation data; 518 official test videos.

**Table VIII. Celeb-DF v2 test AUC by training set.**

| Training set | Model | In-domain test AUC | Celeb-DF AUC [95 % CI] |
|---|---|---|---|
| FF++ c23 | ResNeXt50 + LSTM | 0.627 | 0.602 ± 0.004 |
| FF++ c23 | B0 frame mean (A) | 0.658 | 0.567 ± 0.013 |
| FF++ c23 | B0 tri-stream (C) | 0.669 | 0.566 ± 0.024 |
| FF++ c23 | ShuffleNetV2 + mean | 0.700 | 0.642 ± 0.003 |
| FF++ c23 | MobileNetV3-S + attention | 0.642 | **0.717 ± 0.008** |
| WildDeepfake | ResNeXt50 + LSTM (seed 42) | 0.721 | 0.617 [0.560, 0.667] |
| WildDeepfake | B0 frame mean (A, deployed, seed 42) | 0.808 | 0.654 [0.603, 0.708] |
| WildDeepfake | B0 GRU (B, seed 42) | 0.798 | 0.723 [0.674, 0.770] |
| WildDeepfake | B0 tri-stream (C, seed 42) | 0.769 | **0.741** [0.693, 0.785] |

For the WildDeepfake models, a paired video-level bootstrap gives C − A = +0.086 [0.042, 0.131], B − A = +0.067
[0.032, 0.103] and C − B = +0.018 [−0.006, 0.043]. The in-domain ranking reverses out of domain.

## VI. Discussion
**RQ1 (accuracy cost of efficiency).** On WildDeepfake there is none relative to the Phase-1
architecture. Frozen EfficientNet-B0 features with any head beat frozen ResNeXt50 features with an LSTM
by 7–9 AUC points at 11× fewer MACs. Both use frozen features, so this compares the two designs as built
in this project, not fine-tuned state-of-the-art detectors. On FF++ the gap is smaller but in the same direction
(B0 heads 0.61–0.69 against 0.63), and the two cheapest backbones were the most accurate frozen models
(ShuffleNetV2 0.700 at 2.30 GMACs). Frozen features leave all models far below fine-tuned FF++ detectors, so the
fine-tuning study (RQ6) is needed for competitive FF++ numbers.

**RQ2 (temporal vs frame-level aggregation).** Under single-split selection, the GRU and the tri-stream
head overfit. Their training loss fell to 0.03–0.30 while validation loss rose, and their small
validation lead (not significant under a grouped bootstrap) turned into a test deficit. Cross-validated
selection chose 5 epochs for both, stabilised the GRU (seed std 0.031 → 0.005) and narrowed the gap to
frame averaging, but did not reverse it. With 507 training source videos, the 3.8 k-parameter frame
averager generalised best in-domain. On FF++, the tri-stream head was 1 point above frame averaging (within
seed noise).

**RQ3 (do motion and frequency add information?).** Motion carries signal on its own (0.724), and adding
it to appearance helps (0.793 vs 0.770). Frequency alone is close to chance on these repeatedly
re-compressed internet videos (0.572 test, 0.506 for the CV model's frequency head), and the gate gives
appearance most of the weight (0.73 / 0.16 / 0.12). Gated fusion was the weakest of the four fusion
variants. Equal-weight fusion reached 0.800, still not above frame averaging. Modality dropout
mattered (−2.4 points without it). On FF++ the picture is similar: frequency alone is at chance (0.521), motion
helps most on the identity-swap methods (FaceSwap 0.61 → 0.70) but not on NeuralTextures, and the auxiliary loss
mattered (−3.1 points without it) while modality dropout did not. A post-hoc fuzzy-integral (Choquet) fusion of
the three stream scores, fitted on validation, gained up to 0.012 validation AUC but no test AUC (0.776–0.777 vs
0.785 for a plain mean), so it was not adopted.

**RQ4 (cross-dataset generalisation).** The answer depends on the training data. Trained on WildDeepfake, the
temporal models transfer clearly better than frame averaging: the tri-stream model reaches 0.741 on Celeb-DF
against 0.654 for the deployed frame averager (+0.086, CI excludes 0), even though it was weaker in-domain. This
supports the generalisation part of the hypothesis for in-the-wild training data. It rests on one seed per model
and one dataset pair. Trained on FF++ with frozen features, every B0 and ResNeXt50 model is close to chance on Celeb-DF
(0.55–0.60). Only the light MobileNetV3-S + attention model transferred reasonably (0.717). We did not change the
deployed model on the basis of Celeb-DF, which would turn it into a selection set.

**RQ5 (calibration and abstention).** Platt scaling gives ECE 0.10–0.12. Because the classifiers reach
only about 0.8 AUC, a 10 % selective-risk target forces a wide inconclusive band. The deployed model
abstains on 92 % of test videos, and the band does not transfer exactly (selective risk 8–16 % on test).
The web application therefore reports most in-the-wild uploads as Inconclusive. This is the intended
behaviour of the decision policy, not a defect, but it limits the system's practical value at this
accuracy level.

**Pending.** RQ6 (fine-tuning) needs a GPU. The notebooks are prepared, and the frequency-shortcut check
(c23 vs c40) remains planned.

## VII. Limitations and Ethics
The detector is video-level: it does not localise manipulated pixels or frames, and temporal attention
weights are not localisation. Only the most prominent tracked face is analysed. Latency was measured on
one shared virtual CPU. Absolute numbers will differ on other hardware, although the rankings were
stable across repeats. WildDeepfake supplies face crops made by its authors' detector, not by YuNet, and its sequences are not
full videos, so in-the-wild uploads see a slightly different crop distribution. Its validation split
(85 source videos) is small, and the CV revision of the selection protocol was decided after seeing
test results (it is disclosed and reported alongside the original). The FF++ validation split (280 videos)
over-estimated test AUC by 3–7 points for the fusion heads. All FF++ and Celeb-DF results use frozen
ImageNet features; fine-tuned models may behave differently. The WildDeepfake → Celeb-DF comparison uses one
seed per model. Results on any one dataset may not
transfer to newer generators. Datasets are
used under their research licences and are not redistributed. A consented synthetic test set is
planned under a written protocol that forbids impersonating non-consenting people. The deployed
application keeps uploads private, never sends them to third parties, presents results as statistical
evidence rather than proof, and refuses to output a decision without a validated, calibrated checkpoint.

## VIII. Conclusion
We described VeritasAI, a tri-stream deepfake video detector that takes appearance, temporal-difference
and frequency evidence from a single shared EfficientNet-B0. It needs 11.0× fewer MACs and 3.45× lower
CPU latency than a ResNeXt50-BiLSTM baseline. On WildDeepfake it also clearly outperformed that
baseline architecture (test AUC about 0.79 against 0.72). The additional streams did not pay off,
however: simple averaging of frame probabilities on the same encoder was at least as accurate (0.806)
and is the model we deploy. Frequency evidence was near chance on re-compressed internet video. These
in-domain results support the efficiency part of the hypothesis and not the multi-stream part. On FF++ with
frozen features every model was weak, and the lightest backbones were the most accurate. The generalisation part found
mixed support. Trained on in-the-wild data, the temporal and tri-stream models transferred to Celeb-DF v2
markedly better than frame averaging (0.741 against 0.654). Trained on FF++, frozen models barely transferred at all.
Fine-tuning is the next step.

## Acknowledgment
`<ACKNOWLEDGEMENTS – guide, department, compute providers>`

## References
Only references whose metadata was verified via Crossref or the arXiv API (`results/literature/`) are
cited, except [PLATT] (book chapter without DOI).

- [S1] K. Ravikanth and Hyma J, "A systematic review on methods for detection of deep fake audio, video and image contents using machine learning," in *Proc. RASEFT*, 2024, pp. 29–34, doi: 10.1109/RASEFT61414.2024.00015.
- [S2] R. Singh, D. K. Sharma, and P. K. Jain, "Efficient net-based deep learning: A deep-fake image detection," in *Proc. CCIS*, 2024, pp. 1–3, doi: 10.1109/CCIS63231.2024.10931956.
- [S3] E. F. Ayetiran and Ö. Özgöbek, "A review of deep learning techniques for multimodal fake news and harmful languages detection," *IEEE Access*, vol. 12, pp. 76133–76153, 2024, doi: 10.1109/ACCESS.2024.3406258.
- [S4] D. Li, X. Nie, R. Gong, X. Lin, and H. Yu, "Multi-branch GAN-based abnormal events detection via context learning in surveillance videos," *IEEE Trans. Circuits Syst. Video Technol.*, vol. 34, pp. 3439–3450, 2024, doi: 10.1109/TCSVT.2023.3325451.
- [S5] F. Alrowais *et al.*, "Boosting deep feature fusion-based detection model for fake faces generated by GANs for consumer space environment," *IEEE Access*, vol. 12, pp. 147680–147693, 2024, doi: 10.1109/ACCESS.2024.3470128.
- [S6] A. Mahar, P. Verma, and A. Singh, "Development of fake network for detection of deep fake images and videos with advanced computational intelligence," in *Proc. CE2CT*, 2025, pp. 626–631, doi: 10.1109/CE2CT64011.2025.10939586.
- [S7] V. C. Handaragall and J. S. Metan, "Comprehensive analysis of deep fake detection techniques for images and videos using deep learning," in *Proc. ICICKE*, 2025, pp. 1–5, doi: 10.1109/ICICKE65317.2025.11136286.
- [S8] B. Subburaj and R. Ragavendra, "Deepfake detection using spatio-temporal-structural anomaly learning and fuzzy system-based decision fusion," *IEEE Access*, vol. 13, pp. 82747–82758, 2025, doi: 10.1109/ACCESS.2025.3567523.
- [S9] F. G. Hussain *et al.*, "Fake news detection landscape: Datasets, data modalities, AI approaches, their challenges, and future perspectives," *IEEE Access*, vol. 13, pp. 54757–54778, 2025, doi: 10.1109/ACCESS.2025.3553909.
- [S10] M. Xing, L. He, M. Deng, and R. Lu, "AMONet: Alternating modality optimization network for multimodal rumor detection," *IEEE Trans. Autom. Sci. Eng.*, vol. 23, pp. 11387–11400, 2026, doi: 10.1109/TASE.2026.3700288.
- [S11] Ariyabalan S. A. and S. Sudha, "Multi-modal deep learning framework for fake news, image manipulation and deepfake video detection," in *Proc. IEEE ACROSET*, 2026, pp. 1–6, doi: 10.1109/ACROSET70960.2026.11742565.
- [FFPP] A. Rössler, D. Cozzolino, L. Verdoliva, C. Riess, J. Thies, and M. Nießner, "FaceForensics++: Learning to detect manipulated facial images," in *Proc. ICCV*, 2019, arXiv:1901.08971.
- [WDF] B. Zi, M. Chang, J. Chen, X. Ma, and Y.-G. Jiang, "WildDeepfake: A challenging real-world dataset for deepfake detection," in *Proc. 28th ACM Int. Conf. Multimedia*, 2020, pp. 2382–2390, doi: 10.1145/3394171.3413769.
- [CDF] Y. Li, X. Yang, P. Sun, H. Qi, and S. Lyu, "Celeb-DF: A large-scale challenging dataset for DeepFake forensics," in *Proc. CVPR*, 2020, arXiv:1909.12962.
- [DFDC] B. Dolhansky *et al.*, "The DeepFake Detection Challenge (DFDC) dataset," arXiv:2006.07397, 2020.
- [GUERA] D. Güera and E. J. Delp, "Deepfake video detection using recurrent neural networks," in *Proc. AVSS*, 2018, doi: 10.1109/AVSS.2018.8639163.
- [RESNEXT] S. Xie, R. Girshick, P. Dollár, Z. Tu, and K. He, "Aggregated residual transformations for deep neural networks," in *Proc. CVPR*, 2017, arXiv:1611.05431.
- [EFFNET] M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in *Proc. ICML*, 2019, arXiv:1905.11946.
- [MBV3] A. Howard *et al.*, "Searching for MobileNetV3," in *Proc. ICCV*, 2019, arXiv:1905.02244.
- [SHUFFLE] N. Ma, X. Zhang, H.-T. Zheng, and J. Sun, "ShuffleNet V2: Practical guidelines for efficient CNN architecture design," in *Proc. ECCV*, 2018, arXiv:1807.11164.
- [YUNET] W. Wu, H. Peng, and S. Yu, "YuNet: A tiny millisecond-level face detector," *Mach. Intell. Res.*, 2023, doi: 10.1007/s11633-023-1423-y.
- [DURALL] R. Durall, M. Keuper, and J. Keuper, "Watch your up-convolution: CNN based generative deep neural networks are failing to reproduce spectral distributions," in *Proc. CVPR*, 2020, arXiv:2003.01826.
- [FRANK] J. Frank *et al.*, "Leveraging frequency analysis for deep fake image recognition," in *Proc. ICML*, 2020, arXiv:2003.08685.
- [F3NET] Y. Qian *et al.*, "Thinking in frequency: Face forgery detection by mining frequency-aware clues," in *Proc. ECCV*, 2020, arXiv:2007.09355.
- [LIPS] A. Haliassos *et al.*, "Lips don't lie: A generalisable and robust approach to face forgery detection," in *Proc. CVPR*, 2021, arXiv:2012.07657.
- [MAT] H. Zhao *et al.*, "Multi-attentional deepfake detection," in *Proc. CVPR*, 2021, arXiv:2103.02406.
- [MTL] H. H. Nguyen *et al.*, "Multi-task learning for detecting and segmenting manipulated facial images and videos," in *Proc. BTAS*, 2019, arXiv:1906.06876.
- [OGM] X. Peng *et al.*, "Balanced multimodal learning via on-the-fly gradient modulation," in *Proc. CVPR*, 2022, arXiv:2203.15332.
- [GUO] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. ICML*, 2017, arXiv:1706.04599.
- [GEIF] Y. Geifman and R. El-Yaniv, "Selective classification for deep neural networks," in *Proc. NeurIPS*, 2017, arXiv:1705.08500.
- [PLATT] J. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," in *Advances in Large Margin Classifiers*. Cambridge, MA, USA: MIT Press, 1999.
