# VeritasAI

Computationally efficient, evidence-based **deepfake video detection**: an undergraduate research
project and a secure Django web application.

> **Status (Phase 2).** The pipeline, training engines, calibration, web application and CPU
> benchmarks are implemented and tested. Detectors are trained and evaluated on **WildDeepfake**
> (in-the-wild internet deepfakes) and **FaceForensics++ c23**, and tested out of domain on the 518
> official **Celeb-DF v2** test videos. Fine-tuning (Approach D) still needs a GPU. See [docs/FINAL_IMPLEMENTATION_REPORT.md](docs/FINAL_IMPLEMENTATION_REPORT.md)
> and [docs/BLOCKERS.md](docs/BLOCKERS.md).

## Research idea
One shared, ImageNet-pretrained **EfficientNet-B0** encodes the tracked face in 16 sampled frames.
Three evidence streams are derived from it:

| Stream | Signal | Extra cost |
|---|---|---|
| Appearance | per-frame CNN features → temporal encoder | – |
| Temporal differences | f<sub>t</sub> − f<sub>t−1</sub> of the same features (not optical flow) | one subtraction per frame |
| Frequency | 64-bin azimuthal FFT log-spectrum of each face crop | ≈20 ms per 16-frame video (BENCH-006), no CNN |

A gated fusion head (with modality dropout and auxiliary per-stream losses) produces one logit. A
validation-fitted Platt calibrator, threshold and inconclusive band turn it into one of seven result
states. The central claim is a **hypothesis under test**, not a finding.

### Measured efficiency (CPU, 4 threads, 16 frames × 224 px, batch 1)
| Model | Params | GMACs / video | Mean latency |
|---|---|---|---|
| ResNeXt50 + BiLSTM (Phase-1 baseline) | 29.28 M | 67.65 | 702 ms |
| **EfficientNet-B0 tri-stream (proposed)** | **4.61 M** | **6.16** | **192 ms** |
| MobileNetV3-L tri-stream (light) | 3.49 M | 3.43 | 101 ms |

Raw files: `results/benchmarks/`. Tables: `paper/generated/`.

### Measured detection results (WildDeepfake official test split, 3 seeds, frozen features, CPU)
| Model | Test ROC-AUC | Note |
|---|---|---|
| Phase-1 ResNeXt50 + LSTM | 0.717 ± 0.015 | 67.7 GMACs |
| EfficientNet-B0 tri-stream (proposed) | 0.789 ± 0.015 | cross-validated selection |
| EfficientNet-B0 + GRU | 0.792 ± 0.005 | cross-validated selection |
| **EfficientNet-B0 + frame-probability averaging (deployed)** | **0.806 ± 0.001** | cross-validated selection |

On this dataset the efficient encoder clearly beats the Phase-1 design. The extra tri-stream evidence
does **not** beat simple frame averaging, and the frequency stream alone is near chance (0.57). At a 10 %
target error on decided videos, the deployed model reports most test videos as *Inconclusive*. Details:
`docs/EXPERIMENT_REGISTRY.md` (EXP-W1–W4).

### Measured detection results (FF++ c23 official split, frozen features, 3 seeds; Celeb-DF v2 = out of domain)
| Model | FF++ test AUC | Celeb-DF AUC |
|---|---|---|
| Phase-1 ResNeXt50 + LSTM | 0.627 ± 0.008 | 0.602 ± 0.004 |
| EfficientNet-B0 frame-probability mean | 0.658 ± 0.007 | 0.567 ± 0.013 |
| EfficientNet-B0 tri-stream, gated (pre-registered) | 0.669 ± 0.017 | 0.566 ± 0.024 |
| ShuffleNetV2 + mean (best FF++ test) | 0.700 ± 0.002 | 0.642 ± 0.003 |
| MobileNetV3-S + attention | 0.642 ± 0.006 | 0.717 ± 0.008 |

With frozen ImageNet features FF++ is hard for every head, and FF++-trained models transfer weakly to
Celeb-DF. Trained on WildDeepfake instead, the tri-stream model transferred best to Celeb-DF (AUC 0.741 vs
0.654 for frame averaging; paired bootstrap difference +0.086 [0.042, 0.131]; one seed per model).
Details: EXP-A1–C4, EXP-B1, EXP-X2. Checkpoints are not committed; the commands in
`docs/FINAL_IMPLEMENTATION_REPORT.md` §6 reproduce them.

## Architecture
```mermaid
flowchart LR
  U[Upload] --> V[Container check<br/>magic bytes, limits]
  V --> S[16-frame sampling]
  S --> F[YuNet face tracking<br/>usable-face mask]
  F --> B[Shared EfficientNet-B0]
  F --> Q[FFT spectrum]
  B --> A[Appearance]
  B --> M[Feature differences]
  A & M & Q --> G[Gated fusion]
  G --> C[Platt calibration +<br/>abstention band]
  C --> R[7 result states]
```
Details: [docs/ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md), [docs/RESEARCH_DECISIONS.md](docs/RESEARCH_DECISIONS.md).

## Quick start
```bash
python3 -m venv .venv && source .venv/bin/activate
```
```bash
pip install -r requirements.txt
```
```bash
cp .env.example .env
```
Set `DJANGO_SECRET_KEY` in `.env`, then:
```bash
python manage.py migrate && python manage.py test tests && python manage.py runserver
```
Full instructions (CPU wheels, YuNet, deployment): [docs/INSTALL.md](docs/INSTALL.md).

Without a validated checkpoint every analysis ends in **Model Unavailable**. This is by design: the
app never shows a result from an untrained model.

## Research pipeline
```bash
python -m ml.download instructions                       # dataset access steps
python -m ml.prepare manifest --layout ffpp --root <FFPP> --out data/ffpp
python -m ml.prepare faces --csv data/ffpp/{train,val,test}.csv --out faces/ffpp
python -m ml.features --faces faces/ffpp/<digest> --index faces/ffpp/<digest>/ffpp_{train,val,test}.csv \
       --backbone efficientnet_b0 --out feats/ffpp_efficientnet_b0
python -m ml.train_head --feats feats/ffpp_efficientnet_b0 --head fusion --seeds 3 --cost
python -m ml.report                                       # tables + figures from results/
python -m ml.benchmark --suite all                        # reproduce efficiency numbers
```
GPU notebooks for Kaggle/Colab: `notebooks/00…04`. Protocol: [docs/PHASE2_MASTER_PLAN.md](docs/PHASE2_MASTER_PLAN.md).

## Repository map
| Path | Content |
|---|---|
| `ml/` | Framework-independent research and inference code (see `CLAUDE.md` for a module map) |
| `analysis/`, `accounts/`, `veritasai/` | Django apps, orchestrator, security middleware |
| `templates/`, `static/` | Frontend (no inline code; strict CSP) |
| `configs/experiments/` | Experiment grids for `ml.experiments` |
| `results/` | Committed raw measurements (benchmarks, literature checks) |
| `paper/` | IEEE-style paper (Markdown + LaTeX) and generated tables |
| `docs/` | Plan, progress, decisions, registries, security, viva preparation |

## Responsible use
VeritasAI produces **statistical evidence, not proof**. It analyses one face per video, does not
localise manipulations, and may fail on unseen generators, heavy compression or distribution shift.
Uploaded videos stay on the server, are private to the uploader and can be deleted at any time.
See [docs/SECURITY.md](docs/SECURITY.md).

## Team
Bhoomi Bankapur, Sneha Shettar, Soumya Patil, Subham Mishra · Guide: Amit Kachavimath · `<INSTITUTION>`
