# VeritasAI

Computationally efficient, evidence-based **deepfake video detection**: an undergraduate research
project and a secure Django web application.

> **Status (Phase 2).** The detection pipeline, training engines, calibration, web application and
> CPU efficiency benchmarks are implemented and tested. **No trained detector exists yet**: the
> benchmark datasets (FaceForensics++, Celeb-DF v2) need signed access requests that are pending,
> so no detection accuracy is reported anywhere. See [docs/BLOCKERS.md](docs/BLOCKERS.md) and
> [docs/FINAL_IMPLEMENTATION_REPORT.md](docs/FINAL_IMPLEMENTATION_REPORT.md).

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

Raw files: `results/benchmarks/`. Tables: `paper/generated/`. Detection accuracy: **pending data access**.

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
`<AUTHOR 1>`, `<AUTHOR 2>`, `<AUTHOR 3>`, `<AUTHOR 4>` · Guide: `<GUIDE NAME>` · `<INSTITUTION>`
