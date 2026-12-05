# VeritasAI Phase 2 – Master Plan

Status keys: VERIFIED COMPLETE · IMPLEMENTED BUT NOT YET VALIDATED · EXPERIMENT IN PROGRESS ·
BLOCKED BY EXTERNAL ACCESS · NOT IMPLEMENTED. The live status of each item is in `PROGRESS.md`.

## Research questions
* **RQ1 (efficiency).** How much compute (params, GMACs, CPU latency) does a shared lightweight
  backbone save compared with the ResNeXt50-LSTM baseline, and at what cost in detection performance?
* **RQ2 (temporal).** Does temporal modelling (B) beat frame-level aggregation (A) on cached features?
  Which temporal model (mean/max/LSTM/GRU/TCN/attention) gives the best accuracy per unit of compute?
* **RQ3 (complementarity).** Do temporal feature differences and FFT frequency evidence add
  information beyond appearance (stream ablations, fusion variants)?
* **RQ4 (generalisation).** Does the tri-stream model generalise better from FF++ (c23) to
  Celeb-DF v2 (official 518 test videos), without tuning on Celeb-DF?
* **RQ5 (reliability).** Do validation-fitted calibration and abstention reduce ECE and selective risk?
* **RQ6 (fine-tuning).** Is the extra cost of selective fine-tuning (D) justified by measured gains?

## Stages and dependency order
| Stage | Content | Depends on | Where |
|---|---|---|---|
| 0 | Repository audit, baseline preservation, test baseline | – | `docs/PHASE1_AUDIT.md` |
| 1 | Literature verification, architecture decisions | 0 | `docs/LITERATURE_REVIEW.md`, `RESEARCH_DECISIONS.md` |
| 2 | Dataset access, manifests, leakage-safe partitions | 0 | `ml/datasets.py`, `ml/prepare.py`, `ml/download.py` |
| 3 | Preprocessing + face-strip cache + feature cache | 2 | `ml/faces.py`, `ml/features.py` |
| 4 | Baselines (ResNeXt50-LSTM on cached features; frame-level A) | 3 | `ml/train_head.py` |
| 5 | Backbone × temporal grid (B), 3 seeds for promising configs | 3 | `configs/experiments/stage5_*.json` |
| 6 | Tri-stream + fusion variants (C) | 3 | `ml/nets.FusionHead` |
| 7 | Fine-tuning (D), calibration, ablations | 4–6 | `ml/finetune.py`, `configs/experiments/stage7_*.json` |
| 8 | Celeb-DF cross-dataset; synthetic data | 2, 7 | `notebooks/`, `docs/SYNTHETIC_DATASET.md` |
| 9 | Benchmarks, ONNX, quantisation | 4–6 | `ml/benchmark.py` |
| 10 | Production integration, orchestrator, frontend | 9 | `analysis/`, `templates/` |
| 11 | Security, tests, CI, deployment | 10 | `.github/workflows/ci.yml`, `docs/SECURITY.md` |
| 12 | Paper, documentation, viva, final report | all | `paper/`, `docs/` |

Stages 2–8 need labelled benchmark data. While FF++/Celeb-DF access is pending and the DFDC
sample is not yet downloadable from this container (see `BLOCKERS.md`), the pipeline is verified
end to end on synthetic fixtures. Fixture results are never reported as accuracy.

## Shared experimental protocol
* Video-level unit of analysis. 16 uniformly sampled frames per video by default (5/8/10/16/20 ablation).
* FF++ c23 official split. Fakes are capped at 1:1 per split (method-stratified) for training
  and validation; the test distribution is reported as is.
* Selection on validation ROC-AUC. Threshold by Youden J on validation. Platt calibration on validation.
  The abstention band is the smallest band with validation selective risk ≤ 10 %.
* 3 seeds (42, 43, 44) for final configurations, reported as mean ± std, with a 95 % video-level bootstrap CI for AUC.
* Compute: params, GMACs, CPU latency on 4 threads (mean/std/p50/p95, 3 warm-up + ≥ 15 repeats),
  with neural-network latency reported separately from end-to-end video latency.

## Production model selection rule
Among configurations whose validation AUC is within 0.01 of the best, choose the one with the
lowest CPU latency. Cross-dataset AUC is reported as a property of the chosen model and is never
used to choose it. Deployment requires a v3 checkpoint with calibration and stored metrics.
