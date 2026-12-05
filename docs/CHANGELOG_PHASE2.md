# Phase 2 Changelog

Branch `claude/ecstatic-cori-t64y8m` (stands in for `phase2`; not merged into `main`). Newest last.
Commit hashes are those on the remote branch. Later documentation commits are listed in `git log`.

| Commit | Type | Summary |
|---|---|---|
| f6a594d | chore | Phase 2 roadmap, `CLAUDE.md`, Phase-1 audit (14 findings), master plan, blockers |
| dcc2271 | docs | Literature survey verified against Crossref/arXiv/Semantic Scholar; research decisions RD-01..16 |
| 6432d0d | feat(data) | Dataset registry: FF++ official pair split (SHA-pinned), Celeb-DF 518 test list, DFDC; SHA-256 manifests, union-find identity grouping, leakage checks, resumable Kaggle downloader |
| 2770ae5 | feat(vision) | YuNet (pinned) with recorded Haar fallback; IoU tracking, re-acquisition, EMA smoothing, usable-face masks, sharpness/size quality, config-hashed face-strip caches; FFT band features |
| 39da5c0 | feat(ml) | Backbone zoo (+ShuffleNetV2, EfficientNet-B4); masked temporal heads mean/max/LSTM/GRU/TCN/attention; tri-stream FusionHead with concat/equal/learned/gated fusion, modality dropout, auxiliary losses; unified metrics; validation-only selection (fixes audit F1); 3-seed engine; experiment grids |
| de322ff | feat(inference) | Platt/temperature calibration, validation-fitted abstention band, seven result states, `analyse_video` with real stage reporting and timings, v3 checkpoint format that carries metrics |
| 6f06cdd | perf(inference) | BENCH-001..003: params/GMAC/latency (mean, std, p50, p95), ONNX fp32 parity and speed-up, dynamic INT8 negative result |
| 67d0bdb | test | 30 Phase-2 ML tests (data leakage, preprocessing, heads, calibration, decision policy, checkpoint refusal, ONNX parity) |
| e5ef110 | fix(ml) | Checkpoints trained on synthetic fixtures are tagged and refused by inference; result rows carry a `synthetic` flag |
| 859cb28 | feat(app) | Deterministic orchestrator (thread pool, cancel, stale recovery), model registry from committed result files, structured report, owner-only video streaming, status JSON, `purge_media` |
| 1d08d35 | fix(security) | Magic-byte sniffing, size/rate/concurrency limits, random private storage names, no public media route, POST-only state changes and logout, login throttle, strict CSP, secure-by-default settings, account/video deletion; 22 web tests |
| c4b6174 | feat(ui) | Forensic design system and all pages (landing, research, dashboard, upload, live stages, result, history, settings) with no inline code |
| 77f7031 | feat(ui) | Template filters for reports |
| 42d43fd | ci | GitHub Actions: checks, migration drift, full test suite, guard against committed artefacts |
| 5464e00 | feat(research) | `ml.report`: Markdown/LaTeX tables, latency chart, AUC-vs-cost plot with provenance; synthetic rows excluded; `gflops` key corrected to `gmacs` |
| 43a0384 | docs(notebooks) | Kaggle/Colab notebooks aligned with config-hashed caches, results directory, fusion/modality-dropout ablations |


## 2026-12-05 – WildDeepfake results
* Added `ml/wilddeepfake.py` (streamed download, SHA-256 checks, strip cache, grouped split) and `ml/cv_select.py`
  (grouped k-fold selection). `ml/train_head.py` gained `--fixed-epochs` and `--seed-select`, and
  `ml/benchmark.py` gained `--suite checkpoints`.
* Experiments EXP-W1–W4 run on CPU. The deployed checkpoint is Approach A (RD-20). The results tables, the CV
  record and the dataset provenance are committed in `results/`.
* Web: the research page reads `val_auc_best` and shows decided coverage; the landing page shows the measured
  test AUC range; the hypothesis label is updated. `.gitignore` no longer hides `results/results.csv`.
* Paper and docs updated with measured results and the negative fusion result.

## Behavioural changes relative to Phase 1
* The decision is no longer a 0.5 threshold on an uncalibrated sigmoid. The threshold, calibration and
  inconclusive band come from validation and are stored in the checkpoint.
* "REAL/FAKE" became seven result states. Confidence is shown only when the score is calibrated.
* Analyses run in the background with real stage reporting, not inside the upload request.
* FF++ splits follow the official pair split. Phase-1 checkpoints trained on random splits must be retrained.
* `DEBUG` defaults to False and the secret key is required. Logout requires POST.
* Uploaded media is no longer reachable under `/media/`.

## Preserved
The Phase-1 ResNeXt50-LSTM code (`ml/model.py`, `ml/preprocess.py`, `ml/train.py`, `ml/dataset_loader.py`,
`scripts/diagnose_pipeline.py`) is unchanged and serves as the baseline (benchmarked in BENCH-002).
`ml/evaluate.py` was adapted so it can still evaluate Phase-1 (v1) checkpoints with the unified metric protocol.

## 2026-12-05 – FF++ / Celeb-DF and research studies
* `ml/quantize.py` (static INT8 PTQ study), `ml/fuzzy_fusion.py` (Choquet/Sugeno), `ml/eval_checkpoint.py`
  (frozen cross-dataset evaluation), `ml/per_method.py`, `ml/explain.py` (grounded template explanation, never decides),
  `ml/benchmark.py --suite flow`, `ml/experiments.py --shard`, lock-protected results appends.
* Results: FF++ stage 4–7 grids, EXP-B1, EXP-X1/X2, EXP-Q1, BENCH-008, EXP-OF1, EXP-FZ1 (`results/`).
* Result page shows a "What this result means" card built only from the report's own numbers.
* Paper: FF++ and Celeb-DF sections, RQ4, authors and guide; compiles with pdflatex.
* Branch mirrored to `model/phase2` for the review pull request.
