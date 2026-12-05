# Security & Privacy

Scope: the VeritasAI Django application and its inference pipeline. Threat model: authenticated and
anonymous web users who may upload hostile files, attempt to read other users' data, brute-force
logins or inject markup. Out of scope: host hardening, TLS termination and the reverse proxy, which
belong to the deployment.

## Controls (each is covered by a test in `tests/test_web_phase2.py` unless noted)

| Area | Control | Where |
|---|---|---|
| Upload type | Extension allow-list (mp4, mov, m4v, avi, mkv, webm) **and** magic-byte container sniffing (ISO-BMFF `ftyp`, RIFF/AVI, EBML). The extension must match the detected container. The client MIME type is not trusted. | `analysis/security.py`, `analysis/forms.py` |
| Upload size | `MAX_UPLOAD_SIZE_MB` (default 100) server-side, minimum 1 KiB. Request bodies over 5 MiB stream to temp files. Duration ≤ `MAX_VIDEO_SECONDS` and resolution ≤ 4K are checked before decoding all frames. | settings, `ml/inference.py` |
| Abuse limits | `UPLOADS_PER_HOUR` per user (database-backed). `MAX_ACTIVE_ANALYSES` concurrent jobs per user. Bounded worker pool. | `analysis/views.py`, `orchestrator.py` |
| Storage | Random name `uploads/<user>/<uuid>.<ext>`, file mode 0600, directory mode 0700. The original filename is kept only in the database. No public `/media/` route exists. | `analysis/models.py`, `veritasai/urls.py` |
| Isolation | Every record lookup filters on `owner=request.user` and returns 404 otherwise, for detail, status, video, cancel, delete-video and delete. | `analysis/views.py::_owned` |
| Video streaming | Owner-only `FileResponse` with `Cache-Control: private, no-store`. | `analysis/views.py::video` |
| CSRF / methods | All state changes are POST with CSRF tokens. Logout is POST-only. Destructive forms ask for confirmation. | `accounts/urls.py`, templates |
| Authentication | Django password hashing, min length 10, common/numeric/similarity validators. Login throttle: `LOGIN_FAILURE_LIMIT` failures per IP + username per 15 min returns HTTP 429. Unique e-mail addresses. | `accounts/` |
| Sessions | HttpOnly, SameSite=Lax cookies, 8 h lifetime. `Secure` cookies by default when `DEBUG=False`. Optional SSL redirect, HSTS and proxy header via environment. | `veritasai/settings.py` |
| Secrets | `DJANGO_SECRET_KEY` is required when `DEBUG=False`. A placeholder or empty key raises `ImproperlyConfigured`. `DEBUG` defaults to False. `.env` is git-ignored and CI fails if one is tracked. | settings, `.github/workflows/ci.yml` |
| Browser hardening | Strict CSP (`script-src 'self'; style-src 'self'; object-src 'none'; frame-ancestors 'none'`), `X-Frame-Options: DENY`, `nosniff`, `Referrer-Policy: same-origin`, COOP, Permissions-Policy (camera/mic/geo off). No inline code, no third-party scripts, fonts or CDNs. | `veritasai/middleware.py` |
| Model loading | `torch.load(..., weights_only=True)`, so no pickle code execution. Only VeritasAI checkpoint formats that carry metrics are accepted. Fixture-trained checkpoints are refused. | `ml/inference.py` (tests in `test_ml_phase2.py`) |
| Error handling | Unexpected exceptions become "Analysis Failed" with a generic message. Stack traces go to the server log only. | `orchestrator.run` |
| Untrusted media | Decoding happens in OpenCV inside the worker. Container sniffing rejects non-video payloads early. Run the worker under an unprivileged user in production. | – |

## Privacy
* Videos are never sent to external services. Inference is local, and there is no LLM or third-party API in the pipeline.
* Reports store scores, gate weights, face-track statistics and timings. They contain no frames or face crops.
* Users can delete a single video (the report is kept), a whole analysis, all their videos, or their account (cascade, password confirmation).
* Retention: `python manage.py purge_media` deletes uploads older than `VIDEO_RETENTION_DAYS` and marks stale jobs failed. Schedule it with cron or a systemd timer.
* The admin site lists records without exposing media publicly. Admins are trusted operators.

## Research-data handling
Datasets, face caches, features, checkpoints, ONNX files, databases and media are git-ignored, and CI
fails if any are tracked. FF++, Celeb-DF and DFDC are used under their research licences and are not
redistributed. Dataset-access scripts received by e-mail must be stored privately.

## Production checklist
1. `DJANGO_DEBUG=False`, a strong random `DJANGO_SECRET_KEY`, correct `DJANGO_ALLOWED_HOSTS` and `DJANGO_CSRF_TRUSTED_ORIGINS`.
2. Serve over HTTPS behind a reverse proxy. Set `DJANGO_BEHIND_PROXY=True`, `DJANGO_SSL_REDIRECT=True` and `DJANGO_HSTS_SECONDS=31536000` once HTTPS works.
3. `python manage.py collectstatic`. Serve `static/` from the proxy. **Never** serve `MEDIA_ROOT`.
4. Run with one process per worker pool (e.g. gunicorn `--workers 1 --threads 4`) so `MAX_ACTIVE_ANALYSES` and the model cache behave as configured, or switch the LocMem cache to a shared cache.
5. Schedule `purge_media` daily.
6. Configure `MODEL_CHECKPOINT_PATH` only with a checkpoint whose metrics you have reviewed.

## Known limitations
* The login throttle uses the per-process LocMem cache. Use Redis/Memcached in multi-process deployments.
* Malicious media exploiting decoder bugs cannot be fully excluded. Keep OpenCV/FFmpeg updated and isolate the worker.
* No virus scanning is performed.

## Reporting
Report vulnerabilities privately to the project maintainers (`<TEAM CONTACT E-MAIL>`), not in public issues.
