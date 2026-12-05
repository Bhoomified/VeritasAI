# Final Implementation Report – Phase 2

Date: 2026-12-05 · Branch: `claude/ecstatic-cori-t64y8m`, mirrored to `model/phase2` for review (not merged into `main`)
Status vocabulary: **VERIFIED COMPLETE** · **IMPLEMENTED BUT NOT YET VALIDATED** ·
**EXPERIMENT IN PROGRESS** · **BLOCKED BY EXTERNAL ACCESS** · **NOT IMPLEMENTED**

## 1. Summary
> **Update (late 2026-12-05).** FF++ c23 and Celeb-DF v2 were obtained. FF++ experiments (EXP-A1, B0, B1, C1–C4),
> FF++ → Celeb-DF (EXP-X1) and WildDeepfake → Celeb-DF (EXP-X2) are done. Static INT8 PTQ (EXP-Q1), the optical-flow
> cost study (EXP-OF1), fuzzy-integral fusion (EXP-FZ1) and a grounded explanation layer (EXP-EX1) were added. Rows
> below marked *(updated)* supersede the original text; see §3a.

Every engineering deliverable of Phase 2 is implemented, tested and documented. All computational
cost measurements are done and reproducible. FF++, Celeb-DF and DFDC were initially blocked (B1–B3), so
detectors were first trained and evaluated on **WildDeepfake**, the authors' open release of in-the-wild
internet deepfakes. On its official test split, every EfficientNet-B0 approach beat the reproduced
Phase-1 baseline (test AUC 0.79–0.81 vs 0.72 at 11× fewer MACs). The tri-stream fusion did **not** beat
simple frame-probability averaging (0.789 ± 0.015 vs 0.806 ± 0.001 under cross-validated selection), so
the deployed checkpoint is Approach A. The cross-dataset part of the hypothesis remains untested until
FF++ / Celeb-DF access is granted. After that, the commands in §6 produce those results without code changes.

Test suite: **73 tests pass** on CPU in ~45 s (8 original, 43 ML, 22 web; 2 skip with a reason when YuNet is absent). The same suite runs in
GitHub Actions with `DEBUG=False`.

## 2. Status by deliverable

| # | Deliverable | Status | Evidence |
|---|---|---|---|
| 1 | Repository audit; baseline preserved | VERIFIED COMPLETE | `docs/PHASE1_AUDIT.md` (14 findings; F1 test-set seed selection and F2 identity leakage fixed); Phase-1 modules unchanged except the v1 evaluator |
| 2 | Literature verification (11 survey + 22 foundational) | VERIFIED COMPLETE | `docs/LITERATURE_REVIEW.md`, raw API responses in `results/literature/`; 2 non-matching identifiers rejected |
| 3 | Dataset engineering: registry, manifests, SHA-256, integrity, union-find grouping, leakage abort, FF++ official split, Celeb-DF 518 list, DFDC, resumable downloader | VERIFIED COMPLETE (code + tests) | `ml/datasets.py`, `ml/prepare.py`, `ml/download.py`; split files SHA-pinned (360/70/70 pairs confirmed) |
| 3a | FF++ c23 videos *(updated)* | VERIFIED COMPLETE | 5 000 videos via the official script; official pair split, 1:1 method-stratified: 1 440 / 280 / 280 |
| 3b | Celeb-DF v2 videos *(updated)* | VERIFIED COMPLETE | 518 official test videos (178 real / 340 fake) |
| 3c | DFDC sample | BLOCKED BY EXTERNAL ACCESS | B3 (Kaggle 403: account has not joined the finished competition) |
| 3e | WildDeepfake (Dataset E): download, SHA-256, cache, grouped split | VERIFIED COMPLETE | `ml/wilddeepfake.py`, `results/data_provenance/`, RD-17/18 |
| 3d | Synthetic Dataset D | BLOCKED BY EXTERNAL ACCESS | B5; consent-first protocol in `docs/SYNTHETIC_DATASET.md` |
| 4 | Preprocessing: YuNet + recorded Haar fallback, tracking, smoothing, masks, quality, config-hashed caches | VERIFIED COMPLETE on synthetic video; behaviour on real faces IMPLEMENTED BUT NOT YET VALIDATED | `ml/faces.py`; BENCH-006 |
| 5 | Frozen-feature caches | VERIFIED COMPLETE for EfficientNet-B0 and ResNeXt50 on WildDeepfake. The other 4 backbones are IMPLEMENTED BUT NOT YET VALIDATED | `ml/features.py` |
| 6 | Approaches A, B, C (cached) | VERIFIED COMPLETE on WildDeepfake (EXP-W1–W4, 3 seeds, grouped-CV selection) | `results/results.csv`, `results/cv/wdf_cv.json`, `ml/cv_select.py` |
| 6a | Approach D (fine-tuning) | IMPLEMENTED BUT NOT YET VALIDATED (needs a GPU) | `ml/finetune.py`, ENG-002 |
| 7 | Unified evaluation (AUC, PR-AUC, EER, ECE, Brier, risk–coverage, bootstrap CI, 3 seeds) | VERIFIED COMPLETE (unit tests) | `ml/evaluation.py` |
| 8 | Calibration + abstention + 7 result states | VERIFIED COMPLETE (unit tests); thresholds on real data BLOCKED | `ml/evaluation.py`, `ml/inference.decide` |
| 9 | WildDeepfake experiments: main, baseline, 13 ablations, CV selection | VERIFIED COMPLETE | EXP-W1–W4 in `docs/EXPERIMENT_REGISTRY.md` |
| 9a | Robustness of the deployed model (EXP-W5) | VERIFIED COMPLETE: test AUC 0.807 clean; JPEG q30 0.765; blur σ 2 0.740; 4× downscale 0.752; brightness ±40 ≥ 0.796; 50 % dropped frames 0.798 | `results/robustness_wdf_cv-A.json` |
| 9b | FF++ experiments and cross-dataset (EXP-A1, B0, B1, C1–C4, X1, X2) *(updated)* | VERIFIED COMPLETE (frozen features; D needs GPU) | `results/results.csv`, `results/cross/`, `results/per_method_ffpp.json` |
| 10 | Benchmarks: params, GMACs, CPU latency (mean/std/p50/p95), 3-repeat variance, preprocessing stages, ONNX parity, INT8 | VERIFIED COMPLETE | BENCH-001/002/003/005/006 in `results/benchmarks/` |
| 10a | Preprocessing latency on real face videos | BLOCKED BY EXTERNAL ACCESS | BENCH-004 |
| 11 | Django integration: deterministic orchestrator, model registry, structured reports, owner-only streaming | VERIFIED COMPLETE (tests with mocked outcomes and a real no-model run) | `analysis/orchestrator.py`, `analysis/model_registry.py` |
| 11a | Real trained checkpoint through the inference pipeline (Mode B) | VERIFIED COMPLETE at the pipeline level (`analyse_video` on clips rebuilt from test crops). The result page in a browser with this checkpoint has not been re-screenshotted | deployed checkpoint cv-A (not committed) |
| 12 | Frontend: landing, auth, dashboard, upload workspace, live stages, forensic result, history (search/filter/pagination), research/transparency, settings/privacy | VERIFIED COMPLETE | `templates/`, `static/`; rendered in Chromium, see §4 |
| 13 | Security hardening | VERIFIED COMPLETE (22 web tests) | `docs/SECURITY.md` |
| 14 | CI (GitHub Actions) | VERIFIED COMPLETE | `.github/workflows/ci.yml`; runs on push |
| 15 | GPU notebooks (Kaggle/Colab) | IMPLEMENTED BUT NOT YET VALIDATED (not executed: no GPU, no data) | `notebooks/00…04` |
| 16 | Report generator (tables, figures, provenance) | VERIFIED COMPLETE; accuracy tables generated from 21 real runs | `ml/report.py`, `paper/generated/` |
| 17 | Paper (Markdown + LaTeX) *(updated)* | WildDeepfake, FF++ and Celeb-DF results written; LaTeX compiles (pdflatex, 5 pages, no undefined references) | `paper/` |
| 18 | Documentation set incl. viva and demo guides | VERIFIED COMPLETE | `docs/` (list in `CLAUDE.md`) |
| 19 | Explanation layer *(updated)* | VERIFIED COMPLETE as a deterministic, grounded template that never decides (no LLM; a verifier rejects unsupported numbers and claims) | `ml/explain.py`, RD-21, EXP-EX1 |
| 20 | Static INT8, optical flow, fuzzy fusion *(updated)* | VERIFIED COMPLETE as studies: static INT8 loses accuracy (best val variant: test 0.659 vs 0.808) and is not adopted; dense flow costs 4–1 000 ms per 16 pairs vs 0.01 ms for feature differences; Choquet/Sugeno fusion does not beat the mean on test | EXP-Q1, BENCH-008, EXP-OF1, EXP-FZ1 |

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
| WildDeepfake test AUC, deployed A (cv-A, 3 seeds) | 0.806 ± 0.001 (seed 42: 0.808 [0.779, 0.837]) | EXP-W4 |
| WildDeepfake test AUC, tri-stream C / GRU B (CV) | 0.789 ± 0.015 / 0.792 ± 0.005 | EXP-W4 |
| WildDeepfake test AUC, Phase-1 ResNeXt50 + LSTM | 0.717 ± 0.015 | EXP-W2 |
| Frequency stream alone (test AUC) | 0.572 ± 0.003 (near chance) | EXP-W3 |
| Deployed model: test ECE / decided share / selective risk | 0.122 / 7.6 % / 8.2 % | EXP-W4 |
| Trained-checkpoint latency, interleaved (A / B / C / baseline) | 181 / 185 / 189 / 587 ms | BENCH-007 |
| Cross-dataset generalisation *(updated)* | see §3a | EXP-X1, X2 |

Two corrections made during this phase are recorded rather than hidden:
1. The frequency stream had been estimated at 0.3 ms per frame (RD-04). Measurement showed ~2.4 ms per
   frame. The code was optimised and the record corrected.
2. `deploy_cost` labelled GMACs as "gflops". Renamed, so that a factor-of-two error cannot reach the paper.

## 3a. FF++ / Celeb-DF results (added late 2026-12-05)
| Quantity | Value | Source |
|---|---|---|
| FF++ c23 test AUC: Phase-1 / A frame mean / C tri-stream gated / C motion-both | 0.627 / 0.658 / 0.669 ± 0.017 / 0.685 | EXP-B0, A1, C1 |
| FF++ test AUC, best frozen model (ShuffleNetV2 + mean, 2.30 GMACs) | 0.700 ± 0.002 | EXP-B1 |
| FF++ per-method AUC, C gated (DF / F2F / FS / NT) | 0.75 / 0.63 / 0.70 / 0.60 | `results/per_method_ffpp.json` |
| FF++ → Celeb-DF AUC, all frozen FF++ models (B0/ResNeXt50) | 0.51–0.60 (near chance) | EXP-X1 |
| FF++ → Celeb-DF: MobileNetV3-S + attention / ShuffleNetV2 + mean | 0.717 / 0.642 | EXP-B1 |
| WildDeepfake → Celeb-DF: A / B / C / Phase-1 (seed 42) | 0.654 / 0.723 / 0.741 / 0.617 | EXP-X2 |
| Paired bootstrap C − A on Celeb-DF | +0.086 [0.042, 0.131] | EXP-X2 |
| Static INT8 (percentile, Conv-only): val / test AUC vs fp32 0.808 | 0.719 / 0.659 | EXP-Q1 |

Reading: in-domain the tri-stream head adds about one AUC point over frame averaging on FF++ (within seed noise)
and loses on WildDeepfake. Out of domain, the result depends on the training data: trained on WildDeepfake the
tri-stream model transfers best to Celeb-DF; trained on FF++ with frozen features nothing transfers well. The
deployed checkpoint stays Approach A on WildDeepfake (RD-20), chosen before any Celeb-DF result.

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
| B1 | RESOLVED. Submit the FaceForensics++ access form (https://github.com/ondyari/FaceForensics#access), ideally with an institutional e-mail and the guide named. Store the e-mailed script privately. | All accuracy experiments, the trained checkpoint, Mode B demo |
| B2 | RESOLVED. Submit the Celeb-DF v2 request (https://github.com/yuezunli/celeb-deepfakeforensics). | Cross-dataset evaluation (RQ4) |
| B3 | Optional now (mitigated by WildDeepfake). If a *Join / Late Submission* button appears on the DFDC competition page, accept the rules with the account whose token is saved. Revoke the token that was pasted in chat. | DFDC development sample |
| B4 | Run notebooks on Kaggle/Colab T4 once data are there. No purchase is needed. | Fine-tuning (D), faster feature extraction |
| B5 | Approve the Dataset D protocol and collect signed consent forms. | Synthetic OOD test set |
| – | Fill institution, department and contact placeholders (author and guide names are filled) (`<…>`) in `paper/`, `README.md`, `docs/VIVA_PREPARATION.md`, `docs/SECURITY.md`. | Submission |
| – | Review the branch and decide on merging into `main` (not done without approval). | Release |

## 6. Commands that complete the research once data are available
WildDeepfake (reproduces every result above; ~1.5 h download + ~3 h CPU):
```bash
python -m ml.wilddeepfake index && python -m ml.wilddeepfake build && python -m ml.wilddeepfake split
python -m ml.features --faces faces/wilddeepfake/<digest> --index faces/wilddeepfake/<digest>/wilddeepfake_{train,val,test}.csv --backbone efficientnet_b0 --out feats/wilddeepfake_efficientnet_b0
python -m ml.experiments configs/experiments/wdf_main.json      # then wdf_baseline, wdf_ablations
python -m ml.cv_select configs/cv/wdf_cv.json --var DATA=.
```
FF++ / Celeb-DF:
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
