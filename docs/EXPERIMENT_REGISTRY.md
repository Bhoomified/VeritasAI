# Experiment Registry

Raw results live in `results/` (committed JSON) and `results/runs/<run_id>/` (local, git-ignored).
Only rows whose status is **DONE** contain measured numbers. Nothing here is estimated.

## Measurement environment (BENCH-*)
Intel Xeon @ 2.30 GHz, 4 logical CPUs, Linux 6.18, Python 3.13.18, torch 2.15.0, onnxruntime 1.29.0,
`torch.set_num_threads(4)`, batch = 1 video, 16 × 3 × 224 × 224 float32, random weights (cost does
not depend on weight values), 3 warm-up runs, then N timed runs. "GMAC" = multiply-accumulates/1e9
(torch FlopCounter FLOPs / 2), the convention behind the "GFLOPs" figures in the briefing.

### BENCH-001 – Backbone cost per 16-frame video · DONE · `results/benchmarks/bench_backbones_20261205T074339.json`
| Backbone | Params (M) | GMAC / video | CPU ms mean ± std | p50 | p95 | Briefing (params / GMAC / ms) |
|---|---|---|---|---|---|---|
| MobileNetV3-Small | 0.93 | 0.88 | 36.7 ± 1.8 | 36.4 | 40.1 | 0.93 / 0.88 / ≈84 |
| ShuffleNetV2 ×1.0 | 1.25 | 2.30 | 45.9 ± 8.5 | 43.7 | 57.6 | – |
| MobileNetV3-Large | 2.97 | 3.43 | 103.7 ± 8.7 | 101.0 | 118.9 | 2.97 / 3.43 / ≈189 |
| EfficientNet-B0 | 4.01 | 6.15 | 179.4 ± 8.1 | 177.9 | 195.3 | 4.01 / 6.15 / ≈330 |
| EfficientNet-B4 | 17.55 | 24.03 | 543.0 ± 24.5 | 545.0 | 579.0 | – |
| ResNeXt50-32×4d | 22.98 | 67.65 | 511.3 ± 54.4 | 496.8 | 615.9 | 22.98 / 67.65 / ≈1200 |

**Findings.** Params and GMACs reproduce the briefing exactly, and the **11.0× MAC reduction**
(67.65 / 6.15) is confirmed. Absolute latencies are lower on this CPU than in the briefing (a
different machine), and the latency ratio ResNeXt50 / EfficientNet-B0 is only **2.85×**. EfficientNet-B4
has 2.8× fewer MACs than ResNeXt50 but is *slower*. MACs do not predict CPU latency for depthwise-heavy networks.

### BENCH-002 – Full detectors (backbone + head) · DONE · `results/benchmarks/bench_models_20261205T074415.json`
| Model | Params (M) | GMAC / video | CPU ms mean ± std | p95 | Head-only ms |
|---|---|---|---|---|---|
| ResNeXt50 + 2-layer BiLSTM-256 (Phase-1 baseline) | 29.28 | 67.65 | 702.2 ± 34.5 | 753.9 | 2.62 |
| EfficientNet-B0 + BiGRU head (Approach B) | 4.25 | 6.16 | 198.2 ± 8.2 | 211.0 | 0.50 |
| **EfficientNet-B0 tri-stream gated fusion (Approach C)** | **4.61** | **6.16** | 192.0 ± 10.3 | 207.7 | 1.44 |
| MobileNetV3-L tri-stream gated fusion (Approach C, light) | 3.49 | 3.43 | 101.4 ± 7.8 | 115.9 | 1.41 |

**Findings.** The tri-stream head adds 0.60 M params and less than 0.01 GMAC to the backbone. The
proposed model matches the briefing (4.61 M / 6.16) and meets the **< 500 ms CPU target** for the
neural network alone. Versus the Phase-1 architecture: 6.4× fewer parameters, 11.0× fewer MACs,
3.7× lower latency. The same eager model measured 132–141 ms inside BENCH-003. Run-to-run variance
on this shared VM is up to ±30 % (BENCH-005).

### BENCH-003 – Runtime optimisation of the tri-stream model · DONE · `results/benchmarks/bench_onnx_20261205T074549.json` (40 repeats; replicate of `…074444.json`)
| Runtime | ms mean ± std | p50 | p95 | max \|Δlogit\| vs PyTorch | Size (MB) |
|---|---|---|---|---|---|
| PyTorch eager fp32 | 132.1 ± 16.7 | 131.5 | 169.4 | 0 | 18.4 |
| ONNX Runtime fp32, ORT_ENABLE_ALL | **60.4 ± 7.1** | 59.0 | 68.9 | 3.7e-09 | 18.4 |
| ONNX Runtime dynamic INT8 (weights) | 950.3 ± 41.4 | 940.3 | 1027.1 | 1.4e-04 | 5.4 |

**Findings.** ORT fp32 is 2.2× faster than eager with numerically identical output. The briefing's
"≈ 25 %" gain is reproduced and exceeded on this CPU. Dynamic INT8 is a **negative result**: 3.4×
smaller but 7× slower (ConvInteger kernels without VNNI acceleration on this CPU), so it is not deployed.
Static INT8 with calibration data is future work and needs real faces.

### BENCH-004 – Preprocessing latency on real face videos · PENDING real face videos
Decode + YuNet + tracking cost depends on video resolution and on how many frames contain faces.
It will be measured on DFDC/FF++ clips and reported separately from the neural-network latency.
BENCH-006 gives the content-independent stages and a no-face upper/lower reference.

### BENCH-005 – Latency reproducibility (3 repeats) · DONE · `results/benchmarks/bench005_summary.json` (raw: `results/benchmarks/repeats/`)
Three sequential, independent runs of the backbone and detector suites on the same VM (20 timed runs each).

| Model | Mean of means (ms) | Range of run means | Max p95 |
|---|---|---|---|
| MobileNetV3-Small | 35.1 | 30.2 – 38.1 | 45.0 |
| ShuffleNetV2 ×1.0 | 49.8 | 44.7 – 56.7 | 61.9 |
| MobileNetV3-Large | 108.1 | 100.4 – 120.2 | 130.8 |
| EfficientNet-B0 | 202.6 | 172.6 – 222.7 | 277.2 |
| EfficientNet-B4 | 559.7 | 530.0 – 584.1 | 643.7 |
| ResNeXt50-32×4d | 563.0 | 466.5 – 643.1 | 690.6 |
| ResNeXt50-BiLSTM (Phase-1) | 733.9 | 725.7 – 741.7 | 875.7 |
| EfficientNet-B0 + GRU (B) | 217.7 | 209.0 – 233.9 | 303.0 |
| **EfficientNet-B0 tri-stream (C)** | **212.5** | 209.1 – 216.2 | 253.3 |
| MobileNetV3-L tri-stream (C, light) | 109.1 | 100.5 – 114.6 | 130.4 |

**Findings.** Run means vary by up to 31 % (ResNeXt50) on this shared VM, so single-run latency
differences under ~30 % must not be interpreted. The rankings are stable in every run. Phase-1
baseline / tri-stream latency ratio: 3.36, 3.51, 3.49 (mean **3.45×**). ResNeXt50 / EfficientNet-B0
backbone ratio: 2.70, 3.03, 2.60 (mean 2.78×). The paper reports BENCH-005 means with ranges, and
BENCH-001/002 as the first run.

### BENCH-006 – Preprocessing stage costs · DONE · `results/benchmarks/bench_preprocess_20261205T082046.json`
16 frames, 224 px. JPEG and FFT stages use a fixed random array (their cost does not depend on content).
Decode/detect uses a synthetic 640×360, 300-frame, 12 fps MPEG-4 Part 2 (`mp4v`) video **without faces**, so it measures
decoding plus YuNet on every sampled frame but no tracking or cropping work.

| Stage | ms per video (mean ± std) |
|---|---|
| JPEG q95 round trip (train/serve parity) | 16.6 ± 0.3 |
| FFT radial profile, 64 bins | 19.5 ± 1.8 |
| FFT profile + 4 band descriptors | 23.4 ± 0.7 |
| Decode + YuNet detection, 16 frames (no faces present) | 193.4 ± 23.3 |

**Findings.** (1) RD-04 had estimated the frequency stream at "≈0.3 ms per frame". That estimate was
**wrong by an order of magnitude**: the original numpy implementation measured 36–41 ms per video
(≈2.4 ms per frame, ad hoc runs on 2026-12-05 with stdout only, not saved). Switching to a
single-precision, multi-threaded `scipy.fft` path and one vectorised `bincount` halved it to
19.5 ms (max |Δ| of the z-scored profile 6e-4). The frequency stream therefore costs about 10 % of
the tri-stream network's latency. It is cheap, but not free. (2) Decoding plus face detection costs
about as much as the neural network itself, so end-to-end latency must always be reported separately.

### BENCH-007 – Trained checkpoints, interleaved · DONE · `results/benchmarks/bench_checkpoints_20261205T144517.json`
Network only (backbone + head, batch 1, 16 frames, 4 threads), 5 rounds × 20 runs, rotated order:
A 181.1 ms (sd of round means 27.4), B 184.5 (30.1), C 189.0 (17.7), Phase-1 ResNeXt50 + LSTM 586.5 (41.7).
A, B and C differ by less than the round-to-round noise. The baseline is 3.1–3.2× slower. The single-shot
`cpu_ms_video` column in `results.csv` (5 timed runs) is too noisy for model choice and is not used for it.

## Research-analyst studies (post hoc, on frozen WildDeepfake checkpoints)

### EXP-FZ1 – Fuzzy-integral fusion of the stream scores · DONE · `results/fusion/fuzzy_*cv-C.json`
Question: does fuzzy decision fusion (as in survey S8) of the three auxiliary stream classifiers of the frozen cv-C
tri-stream checkpoint beat the learned gate? Measures were fitted on WildDeepfake **validation** only (988 sequences);
test (806) was scored once per method afterwards (`python -m ml.fuzzy_fusion --samples 5000`).

| Fusion of stream scores | val AUC | test AUC [95 % CI] |
|---|---|---|
| learned gate (checkpoint output) | 0.827 | 0.769 [0.735, 0.799] |
| arithmetic mean | 0.831 | **0.785** [0.752, 0.814] |
| Choquet, Sugeno λ-measure (densities ∝ val AUC − 0.5) | 0.834 | 0.777 [0.744, 0.807] |
| Choquet, general measure (best of 5 000 random monotone measures on val) | **0.839** | 0.776 [0.743, 0.808] |

Per-stream test AUC: appearance 0.757, temporal 0.700, frequency 0.506. Finding: the fuzzy integrals gained on
validation but not on test. The most flexible measure gained most on validation and transferred least, which is the
over-fitting pattern also seen in EXP-W1. Its Shapley values (frequency 0.50) contradict the frequency stream's near-chance
AUC, so the fitted measure should **not** be read as stream importance. The Sugeno measure's Shapley values
(appearance 0.58, temporal 0.35, frequency 0.07) do follow the per-stream AUCs. All differences lie within the bootstrap
CIs. Conclusion: no evidence that fuzzy fusion helps on these features, so it is not adopted (RD-06 unchanged).

### EXP-Q1 – Static INT8 post-training quantisation of the deployed backbone · DONE (accuracy) · `results/quantization/`
`python -m ml.quantize`: the cv-A checkpoint's EfficientNet-B0 is exported to ONNX and quantised with ONNX Runtime static
QDQ (per-channel INT8 weights, UINT8 activations). Activation ranges are calibrated on WildDeepfake **validation** strips.
The trained head, Platt calibration, threshold and band are unchanged. Variants were compared on validation, and only
the best was evaluated on test (the default MinMax/all-ops spec was also run once on test before the comparison began,
as the planned default).

| Variant (calibration · ops quantised · strips) | val AUC fp32 → INT8 | test AUC fp32 → INT8 | test decision agreement |
|---|---|---|---|
| MinMax · all · 64 (planned default) | 0.802 → 0.518 | 0.808 → 0.484 | 74.6 % |
| MinMax · Conv/Gemm/MatMul only · 64 | 0.802 → 0.563 | – | – |
| Percentile · all · 64 / Entropy · Conv only · 64 | out of memory (15 GB) | – | – |
| **Percentile · Conv/Gemm/MatMul only · 8** (best on val) | 0.802 → 0.719 | 0.808 → **0.659** [0.623, 0.697] | 91.2 % |

The ORT fp32 export reproduces the PyTorch test AUC exactly (0.8081), so the loss comes from quantisation. Size:
16.0 → 4.8 MB. Finding: post-training static INT8 is **not usable** for this EfficientNet-B0 (depthwise convolutions,
SiLU and squeeze-excitation sigmoids are known to be quantisation-sensitive). Even the best variant loses 15 AUC points
on test, and decision agreement hides this because most videos are Inconclusive in both. Latency: BENCH-008.
RD-14 stands: deploy ONNX Runtime fp32. Quantisation-aware training would need a GPU (future work).

### BENCH-008 – Static INT8 vs fp32 backbone latency · DONE · `results/benchmarks/bench_int8_static_20261205T193350.json`
EfficientNet-B0 of cv-A, 16 frames, ONNX Runtime, 4 threads, idle CPU, 5 rotated rounds × 20 runs:
fp32 52.3 ms (sd of rounds 1.5); static INT8 MinMax/all ops 45.3 ms (2.1), i.e. 13 % faster but AUC 0.48;
static INT8 Percentile/Conv-only 134.3 ms (7.5), i.e. 2.6× slower, because the inserted QuantizeLinear/DequantizeLinear pairs
around the non-quantised SiLU/sigmoid ops cost more than the INT8 convolutions save (VNNI is available on this CPU).

### EXP-OF1 – Optical-flow motion stream: cost and feasibility · DONE (cost) · `results/benchmarks/bench_flow_20261205T193307.json`
`python -m ml.benchmark --suite flow --strip <WildDeepfake strip>` (idle CPU, 4 threads, 16 frame pairs at 224², 20 runs):

| Motion evidence | ms per 16-pair video | GMACs |
|---|---|---|
| feature differences of cached B0 features (ours) | 0.01 | ≈ 0 |
| OpenCV DIS ultrafast / fast / medium | 4.2 / 24.8 / 55.5 | – |
| OpenCV Farnebäck | 115.1 | – |
| RAFT-small, 4 / 12 refinement iterations (torchvision, weights do not affect cost) | 580.9 / 1 023.6 | 52.7 / 140.6 |

Feasibility analysis. (1) Flow is defined between **consecutive** frames. Our caches hold 16 frames spread over the clip,
so a flow stream needs 16 extra decoded frames per video and a new face-strip cache. WildDeepfake's raw frame archives were
deleted after strip extraction to stay within disk limits, so a flow accuracy experiment would require re-downloading
them (FF++ videos are still available locally). (2) The flow field still has to be encoded, e.g. by a second CNN as in
survey S8. A second B0 would add about 6.15 GMACs and about 180 ms (BENCH-001), roughly doubling network cost, and RAFT-small
alone costs 9–23× the whole B0 backbone in MACs. (3) The classical DIS flow is cheap (4–55 ms) but would need its own
encoder too. Conclusion: a flow stream would cost at least as much again as the entire current detector; the
feature-difference stream is effectively free. RD-03 is kept. An accuracy comparison (DIS-fast + small CNN on FF++)
is left as future work, and no accuracy claim is made in either direction.

### EXP-EX1 – Grounded explanation layer · DONE (functional) · `ml/explain.py`, RD-21
Template sentences built only from the stored report; `verify()` rejects any text with a percentage or state that is not
in the facts, or with proof/localisation claims (3 unit tests). Shown on the result page (screenshots kept locally).

## Detection experiments on FF++ / Celeb-DF (data obtained 2026-12-05; EXPERIMENT IN PROGRESS)

**Execution note (written 2026-12-05, before any FF++ or Celeb-DF result was seen).** FF++ c23 (original +
Deepfakes, Face2Face, FaceSwap, NeuralTextures; 5 000 videos) was downloaded with the official script, and the
518 official Celeb-DF v2 test videos were extracted from the team's licensed archive. The manifest uses the official
pair split with 1:1 method-stratified balancing (`--fake-ratio 1`): train 1 440 / val 280 / test 280 videos
(360 / 70 / 70 identity groups; 0 duplicates, 0 leakage, 0 corrupt). Faces: YuNet, 16 frames, margin 1.3, for FF++
and Celeb-DF alike. The runs use `stage4_baselines`, `stage6_tristream`, `stage7_ablations` and
`stage5_backbone_temporal` **exactly as committed before the data existed** (`--var DATA=.`). Selection, early
stopping, calibration, threshold and band: FF++ val. FF++ test and Celeb-DF: read once per run. No configuration is
added or changed after test results are seen; any later addition is labelled post hoc. The WildDeepfake-trained
CV checkpoints (EXP-W4) are additionally evaluated, frozen, on Celeb-DF with faces re-extracted at their training
margin 1.0 (`ml/eval_checkpoint.py`, EXP-X2).

| ID | Question | Config | Data | Status |
|---|---|---|---|---|
| EXP-A1 | Frame-level baseline (mean prob / mean logit / max), frozen B0 | `configs/experiments/stage4_baselines.json` | FF++ c23 | DONE |
| EXP-B0 | Phase-1 baseline reproduced: ResNeXt50 features + LSTM | stage4_baselines | FF++ c23 | DONE |
| EXP-B1 | Backbone × temporal grid (MBV3-S/L, ShuffleNetV2, B0, ResNeXt50 × mean/max/LSTM/GRU/TCN/attn) | `stage5_backbone_temporal.json` + stage5b | FF++ c23 | DONE |
| EXP-C1 | Tri-stream, gated, md 0.2, aux 0.3, 3 seeds | `stage6_tristream.json` | FF++ → Celeb-DF | DONE |
| EXP-C2 | Stream ablations a, m, f, am, af, mf, amf | `stage7_ablations.json` | FF++ → Celeb-DF | DONE |
| EXP-C3 | Fusion concat / equal / learned / gated; no modality dropout; no aux loss | stage7_ablations | FF++ | DONE |
| EXP-C4 | Frame count 5 / 8 / 10 / 16 (subsampled cache) + 20 (separate cache) | stage7_ablations | FF++ | DONE |
| EXP-D1 | Fine-tuning: unfreeze 0 / 2 / 3 stages, B0 + attn | Kaggle notebook K2 (local package) | FF++ (GPU) | BLOCKED (B4: needs GPU) |
| EXP-X1 | Cross-dataset FF++ → Celeb-DF v2 (518 official test videos) for the final models | `--cross` in all runs | Celeb-DF | DONE |
| EXP-R1 | Robustness: JPEG q, blur, downscale, brightness, dropped frames on the FF++ test set (C gated, seed 42) | `ml/robustness.py` | FF++ | DONE |
| EXP-S1 | Synthetic Dataset D, evaluated separately, then as augmentation | `docs/SYNTHETIC_DATASET.md` | D | BLOCKED (B5) |

### FF++ c23 results (EXP-A1, B0, C1–C4, X1; measured 2026-12-05) · `results/results.csv`, `results/per_method_ffpp.json`
Frozen ImageNet features, 3 seeds (mean ± sd), early stopping/calibration/threshold/band on FF++ val (280 videos),
FF++ test (280, 1:1) and Celeb-DF (518) read once per run. Per-method AUC = that method's 35 test fakes vs all 140 test reals.

| Model | val AUC | FF++ test AUC | Celeb-DF AUC | DF / F2F / FS / NT test AUC |
|---|---|---|---|---|
| Phase-1 baseline ResNeXt50 + LSTM (EXP-B0) | 0.621 | 0.627 ± 0.008 | **0.602 ± 0.004** | 0.72 / 0.56 / 0.60 / 0.64 |
| A frame-probability mean (EXP-A1) | 0.651 | 0.658 ± 0.007 | 0.567 ± 0.013 | 0.79 / 0.60 / 0.61 / 0.64 |
| A frame-logit mean | 0.654 | 0.662 ± 0.008 | 0.561 ± 0.015 | 0.79 / 0.60 / 0.62 / 0.63 |
| A frame max | 0.635 | 0.613 ± 0.006 | 0.551 ± 0.003 | 0.71 / 0.51 / 0.62 / 0.61 |
| **C tri-stream, gated (pre-registered main model, EXP-C1)** | 0.717 | 0.669 ± 0.017 | 0.566 ± 0.024 | 0.75 / 0.63 / 0.70 / 0.60 |
| C tri-stream, motion = both | 0.725 | **0.685 ± 0.033** | 0.577 ± 0.048 | 0.83 / 0.66 / 0.71 / 0.55 |

Stream, fusion and training ablations (EXP-C2–C4, gated unless stated; same protocol):

| Variant | val | test | Celeb-DF | | Variant | val | test | Celeb-DF |
|---|---|---|---|---|---|---|---|---|
| appearance only | 0.684 | 0.681 ± 0.007 | 0.585 | | concat fusion | 0.726 | 0.677 ± 0.007 | 0.571 |
| motion only | 0.698 | 0.650 ± 0.019 | 0.577 | | equal fusion | 0.728 | 0.670 ± 0.025 | 0.579 |
| frequency only | 0.590 | 0.521 ± 0.004 | 0.577 | | learned fusion | **0.744** | 0.672 ± 0.029 | 0.575 |
| appearance + motion | 0.723 | 0.684 ± 0.006 | 0.564 | | no modality dropout | 0.712 | 0.685 ± 0.010 | 0.577 |
| appearance + frequency | 0.707 | 0.682 ± 0.013 | 0.569 | | no auxiliary loss | 0.716 | 0.638 ± 0.011 | 0.557 |
| motion + frequency | 0.720 | **0.689 ± 0.022** | 0.539 | | temperature scaling | 0.717 | 0.669 ± 0.017 (ECE 0.070 vs 0.065) | 0.566 |
| 5 frames | 0.624 | 0.591 ± 0.011 | 0.528 | | 10 frames | 0.687 | 0.677 ± 0.019 | 0.512 |
| 8 frames | 0.672 | 0.588 ± 0.036 | 0.539 | | 16 frames (main) | 0.717 | 0.669 ± 0.017 | 0.566 |

Findings. (1) With frozen ImageNet features FF++ c23 is hard for every head: test AUC 0.61–0.69. The best FF++
models stay far below fine-tuned detectors in the literature, so fine-tuning (EXP-D1, Kaggle notebook K2) is needed
for competitive FF++ numbers. (2) In-domain, the tri-stream model beats frame averaging by about 1 AUC point (0.669
vs 0.658; within seed noise) and the reproduced Phase-1 baseline by 4 points, at 11× fewer MACs. (3) Deepfakes is
easiest (0.71–0.83) and NeuralTextures hardest (0.53–0.64). Motion helps on the identity-swap methods (FaceSwap
0.61 → 0.70), but not on NeuralTextures. (4) Frequency alone is at chance (0.521) and collapses to near-constant
scores (ECE ≈ 0), as on WildDeepfake. (5) The auxiliary loss helps here (−3.1 points without it), which it did not
on WildDeepfake. Modality dropout makes no difference. (6) Fewer frames hurt clearly (5–8 frames: −8 points).
(7) **Cross-dataset: every FF++-trained frozen model is near chance on Celeb-DF (0.51–0.60).** The largest, slowest
model (ResNeXt50 + LSTM) transfers best (0.602), but all CIs are wide and the spread is small. This is the opposite of
the WildDeepfake → Celeb-DF result (EXP-X2), where the tri-stream model transferred best (0.741). Generalisation
claims therefore depend on the training data, and the hypothesis is not supported for FF++ training with frozen features.
(8) Selecting on FF++ val would pick learned fusion (val 0.744), which tests at 0.672. Validation over-estimates
test by 3–7 points for the fusion heads, the same over-fitting pattern as EXP-W1 on 280 validation videos.
The identical configuration run twice (stage 6 and stage 7 `amf`) gave identical numbers (deterministic pipeline).

### EXP-R1 results: robustness of the FF++ tri-stream model (measured 2026-12-05) · `results/robustness_ffpp_C-gated.json`
Checkpoint C gated, seed 42 (FF++ test AUC 0.692 in its run); 280 FF++ test videos; perturbations applied identically
to both classes; calibration and threshold frozen. Single pass, no selection.

| Perturbation | Level | Test AUC | Accuracy | EER | ECE |
|---|---|---|---|---|---|
| none | – | 0.698 | 0.657 | 0.371 | 0.068 |
| JPEG quality | 70 / 50 / 30 | 0.657 / 0.676 / 0.669 | 0.614 / 0.618 / 0.614 | 0.375 / 0.346 / 0.371 | 0.064 / 0.080 / 0.065 |
| Gaussian blur σ | 1 / 2 | 0.646 / 0.618 | 0.607 / 0.611 | 0.386 / 0.386 | 0.089 / 0.079 |
| Downscale factor | 2 / 4 | 0.658 / 0.611 | 0.607 / 0.596 | 0.375 / 0.414 | 0.073 / 0.084 |
| Brightness | −40 / +40 | 0.668 / 0.667 | 0.618 / 0.621 | 0.386 / 0.375 | 0.077 / 0.069 |
| Dropped frames | 25 % / 50 % | 0.669 / 0.634 | 0.629 / 0.589 | 0.379 / 0.407 | 0.088 / 0.049 |

Finding. Every perturbation lowers AUC by 3–9 points from an already weak clean level; blur σ 2 and 4× downscaling
hurt most (−8 to −9), as on WildDeepfake (EXP-W5). JPEG effects are not monotonic in quality (q70 < q50), which at
n = 280 is within noise. The clean value differs from the run's 0.692 because this evaluation re-applies the
inference JPEG round trip to the already JPEG-coded test strips.

### EXP-B1 results: backbone × temporal grid on FF++ (measured 2026-12-05) · stage5 + stage5b
Step 1 (`stage5_backbone_temporal`, 1 seed, `--no-test`): 30 combinations ranked by FF++ **val** AUC only. Top: ShuffleNetV2 +
mean 0.741, ShuffleNetV2 + max 0.738, MobileNetV3-S + attention 0.737 (then MobileNetV3-S mean/max/TCN 0.734–0.736). B0
heads 0.683–0.713; ResNeXt50 heads 0.590–0.651 (lowest of all backbones). Step 2 (stage5b, the top 3 by val, 3 seeds, test and Celeb-DF read once):

| Model | GMACs / CPU ms (BENCH-001) | val AUC | FF++ test AUC | Celeb-DF AUC | test coverage |
|---|---|---|---|---|---|
| ShuffleNetV2 ×1.0 + mean | 2.30 / 50 | 0.741 | **0.700 ± 0.002** | 0.642 ± 0.003 | 17.5 % |
| ShuffleNetV2 ×1.0 + max | 2.30 / 50 | 0.740 | 0.689 ± 0.007 | 0.617 ± 0.004 | 24.3 % |
| MobileNetV3-Small + attention | 0.88 / 35 | 0.741 | 0.642 ± 0.006 | **0.717 ± 0.008** | 13.9 % |

Findings. With frozen ImageNet features, the two cheapest backbones beat EfficientNet-B0 and ResNeXt50 on FF++ validation.
ShuffleNetV2 + mean gave the best FF++ test AUC of all frozen models (0.700, vs 0.669 for the B0 tri-stream and 0.627 for the Phase-1
baseline), at 2.7× fewer MACs than B0 and 29× fewer than ResNeXt50. MobileNetV3-S + attention transferred best to Celeb-DF (0.717)
despite lower FF++ test AUC. The project's selection rule (within 0.01 of the best val AUC → lowest latency; best val over all
FF++ runs = learned fusion 0.744) would choose a MobileNetV3-S model. These are frozen-feature results: shallower
ImageNet features seem to retain more low-level manipulation evidence than deeper ones, which is a hypothesis, not a tested claim.

### EXP-X2 results: frozen WildDeepfake checkpoints → Celeb-DF v2 (measured 2026-12-05) · `results/cross/`
518 official Celeb-DF test videos (178 real, 340 fake), YuNet faces at the checkpoints' training margin 1.0, B0 or
ResNeXt50 features. Checkpoints, calibration, threshold and band are frozen (`python -m ml.eval_checkpoint`).
One deployed seed (42) per approach; no selection was made on Celeb-DF.

| WildDeepfake model (EXP-W4 CV / EXP-W2) | WDF test AUC (this checkpoint) | Celeb-DF AUC [95 % CI] | Celeb-DF coverage / selective risk |
|---|---|---|---|
| A frozen B0 + frame-probability mean (deployed) | 0.808 | 0.654 [0.603, 0.708] | 4.8 % / 8.0 % |
| B frozen B0 + GRU | 0.798 | 0.723 [0.674, 0.770] | 6.9 % / 22.2 % |
| C tri-stream gated fusion | 0.769 | **0.741** [0.693, 0.785] | 7.3 % / 18.4 % |
| Phase-1 baseline ResNeXt50 + LSTM | 0.721 | 0.617 [0.560, 0.667] | 7.5 % / 35.9 % |

Paired video-level bootstrap (2 000 resamples, `results/cross/celebdf_paired_bootstrap_wdf_cv.json`): C − A = +0.086
[+0.042, +0.131]; B − A = +0.067 [+0.032, +0.103]; C − B = +0.018 [−0.006, +0.043].
**Finding.** The in-domain ranking reverses out of domain: the frame-averaging model that was best on WildDeepfake
test is clearly worse on Celeb-DF than both temporal models, and the tri-stream model generalises best (not
significantly better than the GRU). This is the generalisation part of the central hypothesis (RQ4), observed for
one train/test pair and one seed per model; it is not a general proof. The deployment choice (RD-20) was made before
this and is not revised on the basis of Celeb-DF (which would turn Celeb-DF into a selection set).

## WildDeepfake experiments (Dataset E; official test split; CPU, frozen features)
Protocol: val = grouped 15 % of the official train split (85 source videos); test = official test split (806
sequences, 115 source videos), evaluated once per configuration. Raw rows: `results/results.csv`; per-run
details in `results/runs/` (not committed; checkpoints not committed).

| ID | Question | Config | Status |
|---|---|---|---|
| EXP-W1 | Approaches A (frame prob / logit), B (B0 + GRU), C (pre-registered tri-stream), 3 seeds, early stopping and seed selection on val | `configs/experiments/wdf_main.json` | DONE 2026-12-05 (results below) |
| EXP-W2 | Phase-1 baseline reproduced: ResNeXt50 features + LSTM | `configs/experiments/wdf_baseline.json` | DONE 2026-12-05 |
| EXP-W3 | Approach C ablations (streams, fusion, modality dropout, aux loss, frames, temperature scaling); analysis only, original protocol | `configs/experiments/wdf_ablations.json` | DONE 2026-12-05 |
| EXP-W4 | **EXP-WDF-CV**: grouped 5-fold CV selection (pre-registered below) | `configs/cv/wdf_cv.json`, `ml/cv_select.py` | DONE 2026-12-05 (`results/cv/wdf_cv.json`) |
| EXP-W5 | Robustness of the deployed checkpoint (JPEG, blur, downscale, brightness, frame drop) on the WildDeepfake test split | `ml/robustness.py` | DONE 2026-12-05 (`results/robustness_wdf_cv-A.json`) |

### EXP-W1 results (measured 2026-12-05)
| Approach | Head | Val AUC (selected seed) | Test AUC (mean ± sd, 3 seeds) | Test acc | Test EER | Test ECE |
|---|---|---|---|---|---|---|
| A | frame_prob | 0.807 | 0.806 ± 0.007 | 0.718 | 0.267 | 0.123 |
| A | frame_logit | 0.811 | 0.799 ± 0.004 | 0.702 | 0.281 | 0.122 |
| B | GRU | 0.836 | 0.769 ± 0.031 | 0.687 | 0.297 | 0.132 |
| C | tri-stream gated | 0.842 | 0.776 ± 0.004 | 0.691 | 0.290 | 0.117 |

Diagnosis (post hoc, from saved histories and predictions): B and C overfit (train loss 0.03–0.30 while val loss
rises from ~0.53 to 0.8–1.7, best epoch 5–15); A (3.8 k parameters) does not. The val lead of C over A is not
significant (grouped bootstrap 95 % CI of the AUC difference −0.024…+0.084); on test A is better (CI −0.083…+0.004).
The gate weights 59–89 % on appearance. Under the production selection rule the deployed model is B (GRU).

### EXP-W2 result (measured 2026-12-05)
Phase-1 baseline (frozen ResNeXt50 features + LSTM): val AUC 0.805, **test AUC 0.717 ± 0.015**, accuracy 0.651,
EER 0.342, ECE 0.083, 67.66 GMACs per video. It is clearly below all EfficientNet-B0 approaches at 11× the compute.

### EXP-W3 results (analysis only; test AUC mean ± sd over 3 seeds)
| Variant of the tri-stream model | Test AUC | | Variant | Test AUC |
|---|---|---|---|---|
| appearance only | 0.770 ± 0.006 | | gated fusion (pre-registered) | 0.776 ± 0.004 |
| motion only | 0.724 ± 0.012 | | concat fusion | 0.792 ± 0.007 |
| frequency only | 0.572 ± 0.003 | | equal fusion | 0.800 ± 0.018 |
| appearance + motion | 0.793 ± 0.010 | | learned fusion | 0.794 ± 0.019 |
| appearance + frequency | 0.780 ± 0.012 | | no modality dropout | 0.752 ± 0.031 |
| motion + frequency | 0.777 ± 0.016 | | no auxiliary loss | 0.774 ± 0.017 |
| 8 frames instead of 16 | 0.765 ± 0.021 | | temperature scaling instead of Platt | 0.776 ± 0.004 (ECE 0.085) |

Reading: on these heavily re-compressed internet videos the frequency stream alone is close to chance
(val 0.613, test 0.572), consistent with the compression-shortcut risk noted in RD-05. Motion carries some
signal on its own. No variant beats the frame-averaging baseline A (0.806).

### EXP-W4 results: EXP-WDF-CV (measured 2026-12-05)
| Approach | Chosen by CV (fixed epochs) | Mean CV AUC (5 grouped folds) | Test AUC (mean ± sd, seeds 42–44) | Test AUC, deployed seed 42 [95 % CI] | Test EER | Test ECE | Decided on test (seed 42) | Selective risk on decided |
|---|---|---|---|---|---|---|---|---|
| A frame_prob | 20 epochs, wd 0.1 | 0.791 ± 0.020 | **0.806 ± 0.001** | 0.808 [0.779, 0.837] | 0.266 | 0.122 | 7.6 % | 8.2 % |
| B GRU | 5 epochs, hid 64, wd 0.1, drop 0.5 | 0.786 ± 0.025 | 0.792 ± 0.005 | 0.798 [0.762, 0.827] | 0.276 | 0.098 | 20.5 % | 10.9 % |
| C tri-stream gated | 5 epochs, hid 128, wd 0.1, drop 0.5 | 0.790 ± 0.033 | 0.789 ± 0.015 | 0.769 [0.733, 0.800] | 0.278 | 0.113 | 21.1 % | 15.9 % |

Compared with EXP-W1, CV selection removed most of the seed instability of B (sd 0.031 → 0.005) and narrowed
the A–C gap (0.030 → 0.017), but did not reverse it. Tri-stream test stream AUCs (seed 42): appearance 0.757,
motion 0.700, frequency 0.506; mean gate weights 0.73 / 0.16 / 0.12.
**Deployment (RD-20):** CV AUCs are within 0.01, so the rule selects by latency; BENCH-007 orders A < B < C, and
the deployed checkpoint is A (cv-A, seed 42). Checkpoints are not committed. `python -m ml.cv_select configs/cv/wdf_cv.json --var DATA=.`
reproduces them from the feature caches.

### EXP-W5 results: robustness of the deployed checkpoint (measured 2026-12-05)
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

### EXP-WDF-CV protocol (pre-registered 2026-12-05, before any run of it)
This revision was written **after** the EXP-W1 test results were seen. It is reported as a post-hoc protocol
revision, and EXP-W1 remains the primary record.
1. Selection data: the training split only (5,520 sequences, 507 source videos). 5 folds grouped by source video
   (`fold_seed` 7). Validation and test are not read during selection (enforced by a unit test).
2. Candidates (fixed epoch counts, final weights, no early stopping; dropout 0.5 for B and C):
   A frame_prob: epochs {10, 20, 40} × wd {0.01, 0.1}. B GRU and C tri-stream gated (md 0.2, aux 0.3):
   epochs {5, 10, 20} × hidden {64, 128} × wd {0.01, 0.1}.
3. Score: mean ROC-AUC of the held-out folds. Within 0.005 of the best, take the cheapest (fewest epochs, then
   smaller hidden size, then larger weight decay).
4. Final model per approach: retrained on the full training split with the chosen settings, 3 seeds
   (42, 43, 44). The deployed seed is the first (42), fixed in advance with no selection. Calibration, threshold and
   abstention band are fitted on validation. Test is evaluated once.
5. Deployment: unchanged rule (`PHASE2_MASTER_PLAN.md`), applied to mean CV AUC: among approaches within 0.01
   of the best, the lowest CPU latency.
6. Whatever the outcome, both EXP-W1 and EXP-W4 are reported. No further revision will be run on this test set.

## Engineering verification runs (synthetic fixtures – NOT accuracy)
| ID | What was verified | Result |
|---|---|---|
| ENG-001 | `train_head` A/B/C heads train, select on val, calibrate, save v3 checkpoints, write results | pass (tests/test_ml_phase2.py) |
| ENG-002 | `finetune` frame/video modes train with partial unfreezing, Platt calibration, v3 checkpoint loads | pass (manual smoke run, 2026-12-05) |
| ENG-003 | ONNX export parity on a reduced tri-stream model | max \|Δ\| < 1e-4 (test) |
