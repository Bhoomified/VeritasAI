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
on this shared VM is about ±30 %, so BENCH-005 repeats the suite 3 times.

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

### BENCH-004 – Preprocessing latency (decode + YuNet + crop, JPEG + FFT) · PENDING real face videos
Synthetic fixture videos contain no faces. The number will be measured on DFDC/FF++ clips and
reported separately from the neural-network latency.

## Detection experiments (all BLOCKED BY EXTERNAL ACCESS – see BLOCKERS B1–B3)
| ID | Question | Config | Data | Status |
|---|---|---|---|---|
| EXP-A1 | Frame-level baseline (mean prob / mean logit / max), frozen B0 | `configs/experiments/stage4_baselines.json` | FF++ c23 | BLOCKED |
| EXP-B0 | Phase-1 baseline reproduced: ResNeXt50 features + LSTM | stage4_baselines | FF++ c23 | BLOCKED |
| EXP-B1 | Backbone × temporal grid (MBV3-S/L, ShuffleNetV2, B0, ResNeXt50 × mean/max/LSTM/GRU/TCN/attn) | `stage5_backbone_temporal.json` | FF++ c23 | BLOCKED |
| EXP-C1 | Tri-stream, gated, md 0.2, aux 0.3, 3 seeds | `stage6_tristream.json` | FF++ → Celeb-DF | BLOCKED |
| EXP-C2 | Stream ablations a, m, f, am, af, mf, amf | `stage7_ablations.json` | FF++ → Celeb-DF | BLOCKED |
| EXP-C3 | Fusion concat / equal / learned / gated; no modality dropout; no aux loss | stage7_ablations | FF++ | BLOCKED |
| EXP-C4 | Frame count 5 / 8 / 10 / 16 (subsampled cache) + 20 (separate cache) | stage7_ablations | FF++ | BLOCKED |
| EXP-D1 | Fine-tuning: unfreeze 0 / 2 / 3 stages, B0 + attn | notebook 04 | FF++ (GPU) | BLOCKED |
| EXP-X1 | Cross-dataset FF++ → Celeb-DF v2 (518 official test videos) for the final models | – | Celeb-DF | BLOCKED |
| EXP-R1 | Robustness: JPEG q, blur, downscale, brightness on the FF++ test set | `ml/robustness.py` | FF++ | BLOCKED |
| EXP-S1 | Synthetic Dataset D, evaluated separately, then as augmentation | `docs/SYNTHETIC_DATASET.md` | D | BLOCKED (B5) |

## Engineering verification runs (synthetic fixtures – NOT accuracy)
| ID | What was verified | Result |
|---|---|---|
| ENG-001 | `train_head` A/B/C heads train, select on val, calibrate, save v3 checkpoints, write results | pass (tests/test_ml_phase2.py) |
| ENG-002 | `finetune` frame/video modes train with partial unfreezing, Platt calibration, v3 checkpoint loads | pass (manual smoke run, 2026-12-05) |
| ENG-003 | ONNX export parity on a reduced tri-stream model | max \|Δ\| < 1e-4 (test) |
