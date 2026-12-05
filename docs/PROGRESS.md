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
| 9 | Benchmarks: params/GMAC/latency reproduced, ONNX 2.2×, INT8 negative result, 3-repeat variance, preprocessing stages | VERIFIED COMPLETE (BENCH-001..003, 005, 006). Preprocessing on real faces (BENCH-004) BLOCKED |
| 10 | Orchestrator, model registry, frontend redesign (8 pages, strict CSP, rendered and screenshot-checked) | VERIFIED COMPLETE (22 web tests). Mode B UI with a real checkpoint IMPLEMENTED BUT NOT YET VALIDATED |
| 11 | Security hardening, GitHub Actions CI | VERIFIED COMPLETE (tests; CI run on push) |
| 12 | Paper (MD + LaTeX), docs, viva, demo guide, final report | Written. Accuracy sections BLOCKED (B1/B2). LaTeX not compiled here (no TeX) |

## 2026-12-05 – session 1 (continued)
* Web layer: orchestrator, model registry, security hardening and the full frontend committed. Pages
  were rendered in Chromium and checked: no console errors, no CSP violations, mobile layout checked.
  Fixed during that check: wrong URL name on the result page, logout still accepting GET, the hidden
  error box showing on the upload page, and missing vertical spacing.
* Inference refuses fixture-trained checkpoints. `ml.report` excludes synthetic rows.
* `deploy_cost` mislabelled GMACs as `gflops`. Fixed.
* BENCH-005 (3 repeats): latency spread up to 31 %, rankings stable, baseline/tri-stream 3.45×.
* BENCH-006: the frequency stream had been estimated at 0.3 ms per frame but measured ~2.4 ms. The
  FFT was optimised to 19.5 ms per video. RD-04 corrected.
* Notebooks aligned with config-hashed caches and the results directory. CI workflow added.
* Docs: ARCHITECTURE_DECISIONS, SECURITY, INSTALL, SYNTHETIC_DATASET, DEMO_GUIDE, CHANGELOG_PHASE2,
  VIVA_PREPARATION, FINAL_IMPLEMENTATION_REPORT, README. Paper draft (MD + LaTeX).
* GitHub push access was granted mid-session (B6 resolved). The branch is pushed.
* CI caught the OpenCV 5 Haar removal; fixed with `DetectorUnavailable` and a YuNet download step in CI.
* Tests: 64 pass (8 original + 34 ML + 22 web).

## 2026-12-05 – session 1
* Audit written (`docs/PHASE1_AUDIT.md`): 14 findings. The main ones are test-set seed selection (F1)
  and FF++ source-identity leakage (F2), both fixed.
* Network: requested and received a personal environment allowing download.pytorch.org, Kaggle,
  Crossref, arXiv and Semantic Scholar. The Kaggle API still answers 401 (B3).
* ImageNet weights for 6 backbones cached. YuNet downloaded and its SHA-256 verified.
* ML modules rewritten/extended: datasets, prepare, download, faces, features, nets, evaluation,
  train_head, finetune, inference, benchmark, experiments, robustness, fixtures.
* Tests: 38 pass (8 original + 30 new).
