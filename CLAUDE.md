# CLAUDE.md – VeritasAI working memory

Read this first in every new session, then `docs/PROGRESS.md` and `docs/BLOCKERS.md`.

## What this project is
Undergraduate research project (4 members): computationally efficient deepfake **video** detection.
Two deliverables: (1) an evidence-based IEEE-style paper (`paper/`), (2) a secure Django web app.
Central hypothesis (NOT a conclusion): a lightweight tri-stream detector (appearance + temporal
feature differences + FFT frequency evidence on ONE shared frozen CNN) can be competitive and
generalise better at a fraction of the compute of heavier detectors.

## Non-negotiable rules
* Never fabricate metrics, logs, references, DOIs or predictions. Synthetic fixtures
  (`ml/fixtures.py`) verify code paths only and are never reported as accuracy.
* Model selection, early stopping, calibration, thresholds and abstention bands are fitted on
  **validation** only. Test and cross-dataset sets are evaluated once after everything is frozen.
* Splits are by identity/source group (union-find in `ml/datasets.py`); FF++ uses the official pair split.
* No REAL/FAKE output without a validated checkpoint (format `veritas-v3`, must carry metrics).
* Never commit datasets, checkpoints, `.env`, credentials, media, `*.onnx`, `*.npz`, `results/runs/`.
* Work on branch `claude/ecstatic-cori-t64y8m` (session-mandated, stands in for `phase2`). Never merge to main without approval.
  Use Conventional Commits, staging only specific paths.

## Layout
```
ml/            research + inference code (framework independent)
  datasets.py    registry, manifests, SHA-256, integrity, union-find grouping, leakage checks
  download.py    DFDC sample (Kaggle API, resumable), FF++ official splits, access instructions
  wilddeepfake.py WildDeepfake (HF, Apache-2.0) -> face-strip cache, grouped split (index|build|split)
  cv_select.py   grouped k-fold CV selection on the training split (EXP-WDF-CV)
  prepare.py     CLI: manifest | faces (config-hashed JPEG face-strip cache + per-video JSON)
  faces.py       sampling, YuNet/Haar detection, tracking, EMA smoothing, masks, FFT features
  features.py    frozen-backbone feature cache (+meta.json, checksums, resumable)
  nets.py        backbones, temporal heads (mean/max/lstm/gru/tcn/attn), FrameHead (A), FusionHead (C)
  train_head.py  approaches A(frozen)/B/C on cached features; calibration; results/runs/*
  finetune.py    approaches A/D (fine-tuning, AMP, partial unfreezing, accumulation)
  evaluation.py  unified metric protocol (AUC, PR-AUC, EER, ECE, Brier, risk-coverage, bootstrap CI)
  inference.py   production pipeline -> 7 result states (decide()), stage timings
  benchmark.py   params / GMACs / latency (mean,std,p50,p95) / ONNX + INT8 parity
  experiments.py config-driven experiment grids (configs/experiments/*.json)
  report.py      tables + figures from results files
  model.py, preprocess.py, train.py, evaluate.py, dataset_loader.py  = preserved Phase-1 baseline
analysis/      Django app: models, orchestrator (state machine), views, model registry
accounts/      auth, settings/privacy
docs/          living project documentation (see list below)
paper/         IEEE paper (Markdown + LaTeX)
notebooks/     Kaggle/Colab GPU notebooks
results/       committed RAW measurements (benchmarks, literature checks); runs/ is ignored
```

## Commands
```bash
python manage.py test tests            # full suite (73 tests, CPU, ~45 s)
python -m ml.benchmark --suite all     # reproduce efficiency numbers
python -m ml.download instructions     # dataset access steps
```

## Living documents (update as you work)
docs/PHASE2_MASTER_PLAN.md · docs/PROGRESS.md · docs/RESEARCH_DECISIONS.md ·
docs/EXPERIMENT_REGISTRY.md · docs/DATASET_REGISTRY.md · docs/ARCHITECTURE_DECISIONS.md ·
docs/BLOCKERS.md · docs/CHANGELOG_PHASE2.md · docs/FINAL_IMPLEMENTATION_REPORT.md ·
docs/SECURITY.md · docs/INSTALL.md · docs/SYNTHETIC_DATASET.md · docs/DEMO_GUIDE.md · docs/VIVA_PREPARATION.md

## Environment notes
* Cloud container: 4 vCPU Xeon @2.3 GHz, 15 GB RAM, no GPU. Network allowlist: PyPI,
  download.pytorch.org, www.kaggle.com, huggingface.co (+ its CDN hosts), api.crossref.org, arxiv, semanticscholar,
  openaccess.thecvf.com, raw/media.githubusercontent.com. ImageNet weights are cached in ~/.cache/torch.
* YuNet: `ml/weights/face_detection_yunet_2023mar.onnx` (SHA-256 pinned in `ml/faces.py`; ignored by git;
  `python -c "from ml.faces import download_yunet; download_yunet()"`).
* Tests set `VERITAS_OFFLINE=1` so no ImageNet weights are downloaded. CI fetches the SHA-pinned YuNet.
  OpenCV 5 has no Haar `CascadeClassifier`: without YuNet, preprocessing raises `DetectorUnavailable`.
* Fixture-trained checkpoints are refused by inference unless `VERITAS_ALLOW_SYNTHETIC_CHECKPOINT=1` (tests only).
* Paper numbers come only from `results/` via `python -m ml.report`. Detection results exist for WildDeepfake
  (EXP-W1–W5; deployed = Approach A, RD-20), FF++ c23 (EXP-A1/B0/B1/C1–C4) and Celeb-DF v2 cross-dataset (EXP-X1/X2).
  FF++/Celeb-DF caches: `faces/ffpp/`, `faces/celebdf*/`, `feats/ffpp_*`, `feats/celebdf*` (ignored); raw data outside the repo.
  Post-hoc studies: `ml/quantize.py`, `ml/fuzzy_fusion.py`, `ml/eval_checkpoint.py`, `ml/per_method.py`, `ml/explain.py`. WildDeepfake caches live in
  `faces/wilddeepfake/`, `feats/wilddeepfake_*` (ignored); `ml/wilddeepfake.py` rebuilds them. No further protocol
  revision may be run on the WildDeepfake test split (EXPERIMENT_REGISTRY, EXP-WDF-CV §6).
