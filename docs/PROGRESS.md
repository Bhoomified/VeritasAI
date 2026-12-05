# Progress Log

Latest first. Statuses: VERIFIED COMPLETE · IMPLEMENTED BUT NOT YET VALIDATED · EXPERIMENT IN PROGRESS ·
BLOCKED BY EXTERNAL ACCESS · NOT IMPLEMENTED.

## Status board
| Stage | Item | Status |
|---|---|---|
| 0 | Repository audit, original tests (8/8 pass), baseline preserved | VERIFIED COMPLETE |
| 1 | 11 survey DOIs + 22 foundational references verified (Crossref/arXiv), abstracts reviewed | VERIFIED COMPLETE |
| 2 | Dataset registry, manifests, SHA-256, integrity, union-find grouping, leakage checks, FF++ official split | VERIFIED COMPLETE (code + tests) |
| 2 | FF++ c23 (5 000 videos) and Celeb-DF v2 (518 test videos) | VERIFIED COMPLETE. DFDC still BLOCKED (B3) |
| 2 | WildDeepfake (Dataset E): 1,120 archives downloaded and SHA-256 verified, 7,314 sequences cached, grouped split, leakage check passed | VERIFIED COMPLETE |
| 3 | YuNet preprocessing, tracking, smoothing, masks, quality, config-hashed caches | VERIFIED COMPLETE on synthetic video. Face-quality behaviour on real faces IMPLEMENTED BUT NOT YET VALIDATED |
| 3 | Frozen-feature cache with meta/checksums/resume | VERIFIED COMPLETE on WildDeepfake (EfficientNet-B0 at 65 frames/s, ResNeXt50 at 22 frames/s on CPU) |
| 4–7 | Approaches A/B/C on WildDeepfake: main runs, Phase-1 baseline, 13 ablations, grouped-CV selection, 3 seeds each | VERIFIED COMPLETE (EXP-W1–W4). D (fine-tuning) NOT RUN (no GPU) |
| 7 | Deployed checkpoint (Approach A, cv-A seed 42; RD-20) runs end to end through `analyse_video` | VERIFIED COMPLETE (checkpoint not committed; reproducible from caches) |
| 7 | Calibration (Platt/temperature), abstention, risk–coverage, bootstrap CI | VERIFIED COMPLETE (unit tests) |
| 4–8 | FF++ experiments (A1, B0, B1, C1–C4) and cross-dataset FF++→Celeb-DF (X1), WildDeepfake→Celeb-DF (X2) | VERIFIED COMPLETE (frozen features, 3 seeds; X2 one seed) |
| 8 | Synthetic Dataset D | BLOCKED (B5: consent of every depicted person + guide approval) |
| 8 | Robustness of the deployed model on the WildDeepfake test split (EXP-W5) | VERIFIED COMPLETE (AUC 0.807 clean → 0.740 at blur σ 2; gradual degradation) |
| 9 | Benchmarks: params/GMAC/latency reproduced, ONNX 2.2×, INT8 negative result, 3-repeat variance, preprocessing stages | VERIFIED COMPLETE (BENCH-001..003, 005, 006). Preprocessing on real faces (BENCH-004) BLOCKED |
| 10 | Orchestrator, model registry, frontend redesign (8 pages, strict CSP, rendered and screenshot-checked) | VERIFIED COMPLETE (22 web tests). Mode B UI with a real checkpoint IMPLEMENTED BUT NOT YET VALIDATED |
| 11 | Security hardening, GitHub Actions CI | VERIFIED COMPLETE (tests; CI run on push) |
| 12 | Paper (MD + LaTeX), docs, viva, demo guide, final report | WildDeepfake, FF++ and Celeb-DF results written in; LaTeX compiles (5 pages) |
| – | Research studies: static INT8 (EXP-Q1), optical-flow cost (EXP-OF1), fuzzy fusion (EXP-FZ1), grounded explanation (EXP-EX1) | VERIFIED COMPLETE |

## 2026-12-05 – session 3 (FF++ / Celeb-DF)
* FF++ c23 downloaded with the official script (HTTPS mirror), Celeb-DF v2 test videos extracted from the team's
  archive. Execution note pre-registered before any result (EXPERIMENT_REGISTRY).
* FF++ test AUC: Phase-1 0.627, frame mean 0.658, tri-stream gated 0.669 ± 0.017, ShuffleNetV2 + mean 0.700.
  FF++ → Celeb-DF near chance for B0/ResNeXt50 models (0.51–0.60); MobileNetV3-S + attention 0.717.
* WildDeepfake → Celeb-DF (frozen CV checkpoints): tri-stream 0.741, GRU 0.723, frame mean 0.654, Phase-1 0.617.
* Studies: static INT8 PTQ rejected (EXP-Q1, BENCH-008); optical-flow cost (EXP-OF1); fuzzy integrals (EXP-FZ1);
  grounded explanation card on the result page (`ml/explain.py`, RD-21). RD-21–RD-25.
* Paper updated (Tables VII/VIII), authors and guide named, LaTeX compiled. Tests: 73 pass.
* Kaggle notebooks K1–K4 and a guide PDF delivered to the team locally (not committed).

## 2026-12-05 – session 2
* DFDC stayed blocked (the Kaggle token works, but the account has not joined the finished competition). Adopted
  **WildDeepfake** (authors' Hugging Face repository, Apache-2.0, not gated) as Dataset E (RD-17).
* `ml/wilddeepfake.py` streams 72.8 GB archive by archive, verifies SHA-256, samples 16 frames per provided
  face sequence and writes the standard strip cache. The split reproduces the published counts (7,314 sequences).
* EXP-W1: on test, frame averaging (A) 0.806 beat the GRU (0.769) and the tri-stream model (0.776) despite their higher
  val AUC. Diagnosis: the temporal heads overfit, and the 85-video validation set cannot separate the configurations.
* EXP-W2: the Phase-1 ResNeXt50 + LSTM reached 0.717 at 11× the compute.
* EXP-W3 ablations: frequency alone is near chance (0.572), gated was the weakest fusion, modality dropout helps.
* EXP-W4 (pre-registered, disclosed post-hoc revision): grouped 5-fold CV on the training split. Test AUC A 0.806 ± 0.001,
  B 0.792 ± 0.005, C 0.789 ± 0.015. Deployed: A (RD-20), via BENCH-007, an interleaved latency benchmark.
* Web: the research page shows measured rows (the `val_auc_best` column was fixed), and the landing tile shows the measured
  test AUC range. `ml.report` labels run variants.
* Paper (MD + LaTeX) updated with Tables III–V and the discussion of RQ1–3 and RQ5. WildDeepfake DOI verified.
* Tests: 70 pass (adapter, CV-protocol and isolation tests added).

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
