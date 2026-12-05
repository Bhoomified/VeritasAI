# Progress Log

Latest first. Statuses: VERIFIED COMPLETE · IMPLEMENTED BUT NOT YET VALIDATED · EXPERIMENT IN PROGRESS ·
BLOCKED BY EXTERNAL ACCESS · NOT IMPLEMENTED.

## Status board
| Stage | Item | Status |
|---|---|---|
| 0 | Repository audit, original tests (8/8 pass), baseline preserved | VERIFIED COMPLETE |
| 1 | 11 survey DOIs + 22 foundational references verified (Crossref/arXiv), abstracts reviewed | VERIFIED COMPLETE |
| 2 | Dataset registry, manifests, SHA-256, integrity, union-find grouping, leakage checks, FF++ official split | VERIFIED COMPLETE (code + tests) |
| 2 | FF++ / Celeb-DF / DFDC downloads | BLOCKED BY EXTERNAL ACCESS (B1–B3) |
| 3 | YuNet preprocessing, tracking, smoothing, masks, quality, config-hashed caches | VERIFIED COMPLETE on synthetic video. Face-quality behaviour on real faces IMPLEMENTED BUT NOT YET VALIDATED |
| 3 | Frozen-feature cache with meta/checksums/resume | IMPLEMENTED BUT NOT YET VALIDATED (needs real strips) |
| 4–7 | Approaches A/B/C (cached) and D (fine-tune) training engines | VERIFIED COMPLETE as engineering (synthetic fixtures). No real trained model: BLOCKED |
| 7 | Calibration (Platt/temperature), abstention, risk–coverage, bootstrap CI | VERIFIED COMPLETE (unit tests) |
| 8 | Cross-dataset, synthetic Dataset D | BLOCKED BY EXTERNAL ACCESS (B2, B5) |
| 9 | Benchmarks: params/GMAC/latency reproduced, ONNX 2.2×, INT8 negative result | VERIFIED COMPLETE (BENCH-001..003) |
| 10 | Orchestrator, model registry, frontend redesign | see below |
| 11 | Security hardening, CI | see below |
| 12 | Paper, viva, final report | see below |

## 2026-12-05 – session 1
* Audit written (`docs/PHASE1_AUDIT.md`): 14 findings. The main ones are test-set seed selection (F1)
  and FF++ source-identity leakage (F2), both fixed.
* Network: requested and received a personal environment allowing download.pytorch.org, Kaggle,
  Crossref, arXiv and Semantic Scholar. The Kaggle API still answers 401 (B3).
* ImageNet weights for 6 backbones cached. YuNet downloaded and its SHA-256 verified.
* ML modules rewritten/extended: datasets, prepare, download, faces, features, nets, evaluation,
  train_head, finetune, inference, benchmark, experiments, robustness, fixtures.
* Tests: 38 pass (8 original + 30 new).
