# Final Implementation Report – Phase 2

Date: 2026-12-05 · Branch: `claude/ecstatic-cori-t64y8m` (pushed; not merged into `main`)
Status vocabulary: **VERIFIED COMPLETE** · **IMPLEMENTED BUT NOT YET VALIDATED** ·
**EXPERIMENT IN PROGRESS** · **BLOCKED BY EXTERNAL ACCESS** · **NOT IMPLEMENTED**

## 1. Summary
Every engineering deliverable of Phase 2 is implemented, tested and documented. All computational
cost measurements are done and reproducible. **No detector has been trained on real data**, so no
detection accuracy exists anywhere in the repository, the app or the paper. Three dataset-access steps
need a team member (BLOCKERS B1–B3). Once they are done, the commands in §6 produce the missing results
without code changes.

Test suite: **64 tests pass** on CPU in ~16 s (8 original, 34 ML, 22 web; 2 skip with a reason when YuNet is absent). The same suite runs in
GitHub Actions with `DEBUG=False`.

## 2. Status by deliverable

| # | Deliverable | Status | Evidence |
|---|---|---|---|
| 1 | Repository audit; baseline preserved | VERIFIED COMPLETE | `docs/PHASE1_AUDIT.md` (14 findings; F1 test-set seed selection and F2 identity leakage fixed); Phase-1 modules unchanged except the v1 evaluator |
| 2 | Literature verification (11 survey + 22 foundational) | VERIFIED COMPLETE | `docs/LITERATURE_REVIEW.md`, raw API responses in `results/literature/`; 2 non-matching identifiers rejected |
| 3 | Dataset engineering: registry, manifests, SHA-256, integrity, union-find grouping, leakage abort, FF++ official split, Celeb-DF 518 list, DFDC, resumable downloader | VERIFIED COMPLETE (code + tests) | `ml/datasets.py`, `ml/prepare.py`, `ml/download.py`; split files SHA-pinned (360/70/70 pairs confirmed) |
| 3a | FF++ c23 videos | BLOCKED BY EXTERNAL ACCESS | B1 (request form) |
| 3b | Celeb-DF v2 videos | BLOCKED BY EXTERNAL ACCESS | B2 (request form) |
| 3c | DFDC sample | BLOCKED BY EXTERNAL ACCESS | B3 (Kaggle 401: competition rules / key type) |
| 3d | Synthetic Dataset D | BLOCKED BY EXTERNAL ACCESS | B5; consent-first protocol in `docs/SYNTHETIC_DATASET.md` |
| 4 | Preprocessing: YuNet + recorded Haar fallback, tracking, smoothing, masks, quality, config-hashed caches | VERIFIED COMPLETE on synthetic video; behaviour on real faces IMPLEMENTED BUT NOT YET VALIDATED | `ml/faces.py`; BENCH-006 |
| 5 | Frozen-feature caches for 6 backbones | IMPLEMENTED BUT NOT YET VALIDATED | `ml/features.py` (refuses to cache random-weight features) |
| 6 | Approaches A, B, C (cached) and D (fine-tuning) | IMPLEMENTED BUT NOT YET VALIDATED (engineering verified on fixtures) | `ml/train_head.py`, `ml/finetune.py`, ENG-001/002 |
| 7 | Unified evaluation (AUC, PR-AUC, EER, ECE, Brier, risk–coverage, bootstrap CI, 3 seeds) | VERIFIED COMPLETE (unit tests) | `ml/evaluation.py` |
| 8 | Calibration + abstention + 7 result states | VERIFIED COMPLETE (unit tests); thresholds on real data BLOCKED | `ml/evaluation.py`, `ml/inference.decide` |
| 9 | Experiments EXP-A1 … EXP-S1 (accuracy, ablations, cross-dataset, robustness) | BLOCKED BY EXTERNAL ACCESS | `docs/EXPERIMENT_REGISTRY.md`; configs in `configs/experiments/` |
| 10 | Benchmarks: params, GMACs, CPU latency (mean/std/p50/p95), 3-repeat variance, preprocessing stages, ONNX parity, INT8 | VERIFIED COMPLETE | BENCH-001/002/003/005/006 in `results/benchmarks/` |
| 10a | Preprocessing latency on real face videos | BLOCKED BY EXTERNAL ACCESS | BENCH-004 |
| 11 | Django integration: deterministic orchestrator, model registry, structured reports, owner-only streaming | VERIFIED COMPLETE (tests with mocked outcomes and a real no-model run) | `analysis/orchestrator.py`, `analysis/model_registry.py` |
| 11a | Result page with a real trained checkpoint (Mode B) | IMPLEMENTED BUT NOT YET VALIDATED | needs a trained checkpoint |
| 12 | Frontend: landing, auth, dashboard, upload workspace, live stages, forensic result, history (search/filter/pagination), research/transparency, settings/privacy | VERIFIED COMPLETE | `templates/`, `static/`; rendered in Chromium, see §4 |
| 13 | Security hardening | VERIFIED COMPLETE (22 web tests) | `docs/SECURITY.md` |
| 14 | CI (GitHub Actions) | VERIFIED COMPLETE | `.github/workflows/ci.yml`; runs on push |
| 15 | GPU notebooks (Kaggle/Colab) | IMPLEMENTED BUT NOT YET VALIDATED (not executed: no GPU, no data) | `notebooks/00…04` |
| 16 | Report generator (tables, figures, provenance) | VERIFIED COMPLETE (tests); accuracy outputs empty by design | `ml/report.py`, `paper/generated/` |
| 17 | Paper (Markdown + LaTeX) | Draft written; accuracy sections BLOCKED; LaTeX NOT compiled (no TeX here, statically checked) | `paper/` |
| 18 | Documentation set incl. viva and demo guides | VERIFIED COMPLETE | `docs/` (list in `CLAUDE.md`) |
| 19 | Optional LLM explanation layer | NOT IMPLEMENTED (deliberately; ADR-004) | – |
| 20 | Static INT8 quantisation, optical-flow baseline, fuzzy fusion | NOT IMPLEMENTED (recorded as future work) | RD-03, RD-06, RD-14 |

## 3. Measured results (the only numbers in the project)
| Quantity | Value | Source |
|---|---|---|
| Proposed tri-stream detector (EfficientNet-B0) | 4.61 M params, 6.16 GMACs per 16-frame video | BENCH-002 |
| Phase-1 ResNeXt50-BiLSTM | 29.28 M params, 67.65 GMACs | BENCH-002 |
| MAC reduction | 11.0× | BENCH-001/002 |
| CPU latency, mean of 3 runs (4 threads) | 212.5 ms vs 733.9 ms → 3.45× (per run 3.36 / 3.51 / 3.49) | BENCH-005 |
| Backbone latency ratio ResNeXt50 / B0 | 2.78× (mean of 3) | BENCH-005 |
| Between-run spread of means | up to 31 % (rankings stable) | BENCH-005 |
| Frequency stream | 19.5 ± 1.8 ms per video (was ~38 ms before optimisation) | BENCH-006 |
| JPEG parity round trip | 16.6 ± 0.3 ms per video | BENCH-006 |
| Decode + YuNet, 16 frames, 640×360 synthetic, no faces | 193.4 ± 23.3 ms | BENCH-006 |
| ONNX Runtime fp32 vs PyTorch eager | 60.4 vs 132.1 ms (2.2×), max \|Δlogit\| 3.7e-9 | BENCH-003 |
| Dynamic INT8 | 950 ms (7× slower than fp32 ORT), negative result | BENCH-003 |
| Detection accuracy, calibration, generalisation | **not measured** | B1–B3 |

Two corrections made during this phase are recorded rather than hidden:
1. The frequency stream had been estimated at 0.3 ms per frame (RD-04). Measurement showed ~2.4 ms per
   frame. The code was optimised and the record corrected.
2. `deploy_cost` labelled GMACs as "gflops". Renamed, so that a factor-of-two error cannot reach the paper.

## 4. UI verification
All pages were rendered with Playwright/Chromium against a scratch database seeded with **mocked**
analysis outcomes (layout check only; not committed, not demo material). Checked: desktop at 1360 px
and mobile at 390 px; no console errors; no CSP violations; every result state, live stages, history
filters, settings. Defects found and fixed during the check: wrong URL name on the result page, logout
still accepting GET, the hidden error box appearing on the upload page, and missing vertical spacing.
`tests/test_web_phase2.py::test_all_pages_render_without_inline_code` keeps the no-inline-code rule enforced.

## 5. Blockers and what the team must do
| ID | Action (owner: a team member) | Unblocks |
|---|---|---|
| B1 | Submit the FaceForensics++ access form (https://github.com/ondyari/FaceForensics#access), ideally with an institutional e-mail and the guide named. Store the e-mailed script privately. | All accuracy experiments, the trained checkpoint, Mode B demo |
| B2 | Submit the Celeb-DF v2 request (https://github.com/yuezunli/celeb-deepfakeforensics). | Cross-dataset evaluation (RQ4) |
| B3 | On Kaggle, accept the DFDC competition rules with the account whose key is saved. Make sure the saved network secret is the legacy `kaggle.json` username + key (HTTP Basic), not a bearer-style token, or change the secret type to match. | DFDC development sample |
| B4 | Run notebooks on Kaggle/Colab T4 once data are there. No purchase is needed. | Fine-tuning (D), faster feature extraction |
| B5 | Approve the Dataset D protocol and collect signed consent forms. | Synthetic OOD test set |
| – | Fill author, guide and institution placeholders (`<…>`) in `paper/`, `README.md`, `docs/VIVA_PREPARATION.md`, `docs/SECURITY.md`. | Submission |
| – | Review the branch and decide on merging into `main` (not done without approval). | Release |

## 6. Commands that complete the research once data are available
```bash
python -m ml.prepare manifest --layout ffpp --root <FFPP> --out data/ffpp
python -m ml.prepare manifest --layout celebdf --root <CELEBDF> --out data/celebdf --test-only --fake-ratio 0
python -m ml.prepare faces --csv data/ffpp/train.csv data/ffpp/val.csv data/ffpp/test.csv --out faces/ffpp
python -m ml.prepare faces --csv data/celebdf/test.csv --out faces/celebdf
python -m ml.experiments configs/experiments/stage4_baselines.json      # then stage5, stage6, stage7
python -m ml.report                                                     # fills paper/generated/
```
Then set `MODEL_CHECKPOINT_PATH` to the checkpoint chosen by the selection rule (PHASE2_MASTER_PLAN) and
update Tables III–V and Section VI of the paper from `paper/generated/`.

## 7. Risks to watch when results arrive
* The frequency stream may learn compression artefacts. Check frequency-only AUC on c23 vs c40 and on Celeb-DF.
* Gate collapse onto appearance. Monitor validation gate entropy and the `a` vs `amf` ablation.
* The face-ratio threshold of 0.5 is unvalidated. Re-check AUC by face-ratio bin on validation.
* Latency varies ±30 % on shared VMs. Repeat benchmarks on the deployment machine.
