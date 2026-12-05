# Architecture Decisions

Architecture Decision Records (ADRs) for VeritasAI Phase 2. Research and model choices (backbone,
calibrator, fusion) are recorded separately in `RESEARCH_DECISIONS.md` (RD-xx).
Format: context → decision → consequences → status.

## System overview

```mermaid
flowchart LR
  subgraph Browser
    UI[Templates + app.js<br/>no inline code, strict CSP]
  end
  subgraph Django["Django modular monolith"]
    ACC[accounts<br/>auth, throttle, privacy]
    VIEWS[analysis.views<br/>upload, detail, status JSON,<br/>owner-only video stream]
    SEC[analysis.security<br/>magic bytes, quotas, hashing]
    ORCH[analysis.orchestrator<br/>deterministic state machine]
    REG[analysis.model_registry<br/>checkpoint card + benchmark files]
    DB[(SQLite<br/>AnalysisRecord)]
    MEDIA[(Private media<br/>not web-routed)]
  end
  subgraph ML["ml/ (framework independent)"]
    INF[inference.analyse_video]
    FACES[faces: sampling, YuNet,<br/>tracking, masks, FFT]
    NETS[nets: shared backbone +<br/>tri-stream FusionHead]
    EVAL[evaluation: calibration,<br/>abstention policy]
  end
  UI -->|XHR upload / poll| VIEWS
  VIEWS --> SEC
  VIEWS --> ORCH
  ORCH --> INF
  INF --> FACES --> NETS --> EVAL
  ORCH --> DB
  VIEWS --> MEDIA
  REG -->|reads| RES[(results/ JSON + CSV)]
  VIEWS --> REG
```

## Analysis state machine

```mermaid
stateDiagram-v2
  [*] --> queued: upload validated
  queued --> cancelled: cancel
  queued --> loading_model
  loading_model --> validating_video
  validating_video --> extracting_faces
  extracting_faces --> running_model
  running_model --> calibrating
  calibrating --> done
  loading_model --> done: Model Unavailable
  validating_video --> done: Unsupported Video
  extracting_faces --> done: Insufficient Facial Evidence
  loading_model --> cancelled: cancel requested
  validating_video --> cancelled
  extracting_faces --> cancelled
  running_model --> cancelled
  done --> [*]
  cancelled --> [*]
```

`done` carries one of seven result states: Likely Authentic, Likely Manipulated, Inconclusive,
Insufficient Facial Evidence, Unsupported Video, Model Unavailable, Analysis Failed. Any unexpected
exception becomes Analysis Failed with a generic message. Details are logged server-side only.

## Decision policy (`ml.inference.decide`)

```mermaid
flowchart TD
  A[calibrated p, threshold t, band b, face ratio r] --> B{r < min_face_ratio?}
  B -- yes --> IFE[Insufficient Facial Evidence]
  B -- no --> C{"|p - t| < b ?"}
  C -- yes --> INC[Inconclusive]
  C -- no --> D{p ≥ t?}
  D -- yes --> LM[Likely Manipulated]
  D -- no --> LA[Likely Authentic]
```

t, b and the calibration map are fitted on validation data and stored in the checkpoint. The web
layer never computes or overrides them.

---

### ADR-001 – Keep ML code framework independent (`ml/`) · Accepted
**Context.** Phase 1 mixed preprocessing into Django services, which made the research scripts and
the web app drift apart (audit F7, F12).
**Decision.** All preprocessing, models, calibration and decision logic live in `ml/` and are used
unchanged by training scripts, notebooks, benchmarks and the web app. Django calls one function,
`ml.inference.analyse_video`.
**Consequences.** Train/serve parity is enforced by construction: the same JPEG round trip, the same
face crop and the same FFT features. `ml/` can be tested without a database (`SimpleTestCase`).

### ADR-002 – Django modular monolith with SQLite · Accepted
**Context.** Single-lab deployment, a handful of users, analyses take a few seconds on CPU.
**Decision.** Keep Django 4.2 with two apps (`accounts`, `analysis`) and SQLite with a 20 s busy
timeout. The `report` JSONField stores the structured outcome.
**Consequences.** No extra services to run. Moving to PostgreSQL only needs `DATABASES` changed,
since the models use no SQLite-specific features.

### ADR-003 – In-process background worker instead of Celery · Accepted
**Context.** Phase 1 ran inference inside the request (F9), which blocked the worker and timed out.
**Decision.** `analysis.orchestrator` uses a bounded `ThreadPoolExecutor` (`ANALYSIS_WORKERS`,
default 1), plus a per-user active-analysis limit. The model is cached per process (`lru_cache`).
`ANALYSIS_ASYNC=False` runs inline for tests and demos. `recover_stale()` marks analyses orphaned by
a restart as failed.
**Consequences.** No broker to operate. Jobs do not survive a process restart and are then reported
honestly. Celery can replace `submit()` without changing views, because the job only needs a record id.

### ADR-004 – Deterministic orchestrator; no LLM in the decision path · Accepted
**Context.** The briefing allowed an optional LLM explanation but forbade it from deciding.
**Decision.** Stages are a fixed sequence reported by the ML pipeline itself (`progress` callback).
The report is generated from model outputs only. No LLM is called, and no video leaves the server.
**Consequences.** Every result is reproducible from the checkpoint and the video. If an explanation
layer is added later, it may only paraphrase `record.report` and must be labelled as generated.

### ADR-005 – Honest results only (validated checkpoints, calibrated confidence) · Accepted
**Decision.**
* `load_checkpoint` accepts only `veritas-v2/v3` checkpoints that carry evaluation metrics, loads them
  with `weights_only=True`, and refuses checkpoints flagged `synthetic_fixture`.
* No checkpoint → Model Unavailable at the first stage. No face processing runs and no score is shown.
* "Confidence" is shown only when the score is calibrated. Otherwise the UI says "uncalibrated model score".
* Gate weights and auxiliary stream scores are labelled as model weighting, not explanation.
* The research page reads committed result files at request time and shows "Pending" where no
  measurement exists. Synthetic runs are filtered out.

### ADR-006 – Privacy-preserving media handling · Accepted
**Decision.** Uploads are stored as `uploads/<user_id>/<uuid>.<ext>` with mode 0600 under
`MEDIA_ROOT`, which has no public URL route. The owner streams a video through an authenticated view
(`Cache-Control: private, no-store`). Users can delete a video (the report is kept), delete a record,
delete all videos, or delete their account (cascade). `purge_media` enforces `VIDEO_RETENTION_DAYS`.
**Consequences.** Reports contain scores and face-track statistics only, never frames.

### ADR-007 – Strict CSP, first-party assets, no inline code · Accepted
**Decision.** `SecurityHeadersMiddleware` sends `default-src 'self'`, `script-src 'self'`,
`style-src 'self'`, `frame-ancestors 'none'` and a restrictive Permissions-Policy. Templates contain no
`style=`, inline `<script>` or `on*=` handlers (a test enforces this). Geometry such as meter
positions and bar widths is passed as `data-*` attributes and applied by `app.js` through CSSOM.
**Consequences.** XSS through injected markup cannot execute script. No CDN or font service is used.

### ADR-008 – Content-addressed, config-hashed caches · Accepted
**Context.** Phase 1 caches could silently mix preprocessing settings (F7).
**Decision.** Face strips are written to `faces/<set>/<PreprocessConfig.digest()>/<sha256-prefix>.jpg`.
Feature caches record per-split SHA-256 and the preprocessing config in `meta.json`.
`ml.prepare.faces_dir` refuses to pick between several configs.
**Consequences.** Changing frames, margin or detector produces a new cache automatically. Stale reuse
is impossible without passing a digest explicitly.

### ADR-009 – ONNX Runtime fp32 as the deployment runtime option · Accepted (pending trained model)
**Decision.** `ml.benchmark --suite onnx` exports the full tri-stream model and checks logit parity
against PyTorch. fp32 ORT is 2.2× faster than eager on the benchmark CPU. Dynamic INT8 is rejected
(7× slower). See RD-14 and BENCH-003. The web app currently runs PyTorch eager. Switching requires
re-checking parity on the trained checkpoint first.

### ADR-010 – Continuous integration · Accepted
**Decision.** `.github/workflows/ci.yml` runs `manage.py check`, a migration-drift check and the full
test suite on CPU, with `DJANGO_DEBUG=False` and `VERITAS_OFFLINE=1`. It fails if checkpoints, ONNX
files, feature caches, databases, media or `.env` files are tracked.
