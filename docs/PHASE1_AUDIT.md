# Phase 1 / ML-v2 Technical Audit

Audit date: 2026-12-05 · Audited commit: `4cf3f8a` ("ML v2: cached pipeline, 4 research approaches")

## 1. Environment at audit time

| Item | Value |
|---|---|
| Container | Linux, 4 vCPU, 15 GB RAM, **no GPU** (no `nvidia-smi`) |
| Python | 3.13.18 |
| Installed for audit | torch 2.15.0, torchvision 0.29.2, Django 4.2.30, opencv-python-headless 5.1.0, scikit-learn 1.9.1, onnx 1.23.2, onnxruntime 1.29.0 |
| Pinned in `requirements.txt` | Django 4.2.16, torch 2.4.1, numpy 1.26.4 … (the pins have no wheels for Python 3.13, so the audit used current releases; see `requirements.txt` update) |

## 2. Baseline test run (before any modification)

```
python manage.py check   -> System check identified no issues (0 silenced).
python manage.py test -v 2 -> Ran 8 tests in 0.607s  OK
```

All 8 original tests passed (3 web, 5 ML). No test exercised training, face detection, the
v2 heads, fusion or inference on a real checkpoint.

## 3. Repository structure

* `veritasai/` Django settings (SQLite, env-based secret key with an insecure default).
* `accounts/` registration (UserCreationForm + email) and Django auth views.
* `analysis/` `AnalysisRecord` model, upload form (extension, size, declared MIME), synchronous
  analysis in the request thread, owner-scoped views, POST-only deletion.
* `ml/` two generations of code:
  * **v1 baseline**: `model.py` (ResNeXt50 → 2-layer BiLSTM), `preprocess.py` (Haar cascade),
    `dataset_loader.py`, `train.py`, `evaluate.py`, `metrics.py`, `device.py`.
  * **v2**: `faces.py` (YuNet + Haar fallback, IoU tracker, JPEG face strips, FFT radial
    profile), `prepare.py` (manifests + face extraction), `features.py` (frozen-backbone cache),
    `nets.py` (backbones, temporal heads, tri-stream `FusionHead`), `train_head.py`
    (approaches B/C), `finetune.py` (A/D), `inference.py`, `benchmark.py`, `report.py`.
* `notebooks/00–04` Kaggle/Colab notebooks for the four approaches.
* `templates/`, `static/css/app.css` minified single-line templates and CSS.

## 4. Findings

Severity: **H** = invalidates results or security, **M** = correctness or robustness, **L** = quality.

| # | Sev | Area | Finding | Resolution in Phase 2 |
|---|---|---|---|---|
| F1 | **H** | `ml/train_head.py` | With `--seeds > 1`, the checkpoint kept is the seed with the **best test AUC** (`res["test"]["auc"] > best_auc`). That is model selection on the test set. | Select by validation AUC. Test is evaluated only after selection. |
| F2 | **H** | `ml/prepare.py` FF++ | Fake videos `TTT_SSS.mp4` are grouped by target id `TTT` only. The source identity `SSS` can land in another split, so the same face appears in train and test. The official FF++ split (pairs) is not used. | Use the official FF++ `train/val/test.json` pair splits. For custom splits, use union-find grouping over every identity a video involves. A leakage test enforces it. |
| F3 | **H** | v1 `ml/train.py` | The validation split is a single random video (`[n-1, 1]`). `best_loss` is the minimum *training* batch loss. The checkpoint is saved regardless. No real validation. | Kept for reproducibility as the legacy baseline. The reproducible baseline is re-implemented as `resnext50_32x4d` + `lstm` head on cached features with proper validation. |
| F4 | M | v1 preprocessing | Haar cascade, 15 % padding, non-square crops stretched to 224², and **full frame used when no face is found**, counted only in a log. | v2 pipeline: YuNet (verified hash) → tracker → EMA box smoothing → square crop. Missing-face masks are carried to the model and to the abstention logic. |
| F5 | M | `ml/faces.py` | Frames with no detection silently reuse the previous box. If no face is found at all, a centre crop is fed to the model. The detector actually used is not recorded. | Per-frame `face_mask` and quality score. The detector name is recorded in the cache metadata and in every analysis result. |
| F6 | M | Inference | Fixed `UNCERTAIN_BAND` around a Youden threshold. Confidence is a linear rescaling of the raw sigmoid, labelled "confidence" though uncalibrated. Only REAL/FAKE/failure states. | Temperature scaling fitted on validation data, ECE/Brier reporting, and an explicit 7-state decision policy (Likely Authentic … Analysis Failed). |
| F7 | M | Caches | Face strips keyed only by `sha1(video_path)`. Changing frame count, detector or crop margin silently reuses stale strips. | The cache key includes a preprocessing-config hash, and a JSON sidecar records the configuration. Mismatches are refused. |
| F8 | M | Fusion | Gates are softmax weights over projected stream embeddings. There is no gate-entropy or dominance monitoring and no fixed/equal/concat baselines, so the ablation set is incomplete. | Fusion modes `concat`, `equal`, `learned` (scalar), `gated` (per-sample), plus gate statistics logging and per-stream logits. |
| F9 | M | Frequency stream | A 64-bin radial profile, z-normalised per frame. The JPEG round-trip is applied identically to real and fake, which is good. No high-frequency energy or band ratios. | Adds band-energy ratios and a high-frequency share, plus a documented shortcut check (frequency-only model on the same JPEG pipeline). |
| F10 | M | Web | Analysis runs synchronously inside the upload request, and the "loading" page is unused. `MAX_UPLOAD_SIZE_MB` is enforced only after Django has received the file. | Deterministic orchestrator with real stage tracking, optional background thread, `DATA_UPLOAD_MAX_MEMORY_SIZE`/decode limits. |
| F11 | M | Security | Upload type is checked by extension and *client-declared* MIME only. Files are stored under the user-supplied name (Django sanitises it but keeps it). Logout is a GET link (deprecated in Django 4.1, removed in 5.0). Insecure default `SECRET_KEY` is accepted with `DEBUG=False`. No rate limiting or retention policy. | Magic-byte container sniffing, UUID storage names, POST logout, production settings guard, per-user upload rate limit, retention command, secure deletion. |
| F12 | L | Metrics | Different metric functions in v1 (`metrics.py`, fixed 0.5) and v2 (`evalutils.py`). No PR-AUC, specificity, confusion matrix, ECE, Brier or confidence intervals. | A single `ml/evaluation.py` protocol used by every approach. |
| F13 | L | Benchmarks | `time_it` has no repeats or percentiles. GFLOPs counted as FLOPs/2 (MACs) without saying so in outputs. | `ml/benchmark.py` reports mean/std/p50/p95 over repeated runs, thread count and hardware, and states the MAC convention explicitly. |
| F14 | L | Repo hygiene | `requirements.txt` pins are unavailable for Python ≥ 3.13. There is no CI. | Updated, range-pinned requirements and a GitHub Actions workflow. |

## 5. Things that are correct and were preserved

* Owner scoping (`get_object_or_404(..., owner=request.user)`) on every record view.
* POST-only deletion, CSRF middleware, `X_FRAME_OPTIONS=DENY`, `nosniff`.
* `torch.load(..., weights_only=True)` and format checks: no arbitrary pickle execution.
* Refusal to produce a REAL/FAKE result without a trained checkpoint.
* The JPEG-q95 round-trip at inference, matching the JPEG face-strip training data (train/serve parity).
* Feature caching: the backbone runs once per frame.

## 6. Known limitations confirmed

Repeated video decoding (v1), repeated CNN extraction (v1), inadequate validation (v1), identity
leakage risk (F2), Haar limitations (F4), inconsistent crops (F4/F5), ResNeXt50 cost (see
`docs/EXPERIMENT_REGISTRY.md` → BENCH-001), fixed threshold (F6), class imbalance (handled via
`pos_weight` in v2, absent in v1), missing-face handling (F5), uncalibrated confidence (F6).
**No trained checkpoint exists in the repository or in the audit environment.**
