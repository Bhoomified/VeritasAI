# Installation

Tested on Linux (Python 3.13, CPU only). The lower bounds in `requirements.txt` keep Python 3.9–3.12
installs working (e.g. Apple Silicon). Exact tested versions are in `requirements-lock.txt`.

## 1. Environment
```bash
python3 -m venv .venv
```
```bash
source .venv/bin/activate
```
CPU-only PyTorch (smaller download; skip on macOS, where the default wheel is fine):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```
```bash
pip install -r requirements.txt
```

## 2. Configuration
```bash
cp .env.example .env
```
Edit `.env`: set `DJANGO_SECRET_KEY` (for example the output of
`python -c "import secrets; print(secrets.token_urlsafe(50))"`). Keep `DJANGO_DEBUG=True` only for
local development. `.env` must never be committed.

## 3. Database and checks
```bash
python manage.py migrate
```
```bash
python manage.py check
```
```bash
python manage.py test tests
```
The tests run on CPU in under a minute and need no network or weights (`VERITAS_OFFLINE=1` is set by the tests).

## 4. Model assets (needed for real preprocessing and training)
YuNet face detector (SHA-256 pinned, stored in the git-ignored `ml/weights/`):
```bash
python -c "from ml.faces import download_yunet; download_yunet()"
```
ImageNet backbone weights are downloaded by torchvision on first use into `~/.cache/torch`.
If YuNet is unavailable, preprocessing falls back to OpenCV Haar cascades and records which detector was used.
OpenCV 5 no longer ships `CascadeClassifier` in the main module, so with OpenCV ≥ 5 (the tested version)
**YuNet is required**. Without it, preprocessing stops with a clear "face detector unavailable" error and
the web app reports *Model Unavailable*.

## 5. Run the web app
```bash
python manage.py runserver
```
Open http://127.0.0.1:8000. Without `MODEL_CHECKPOINT_PATH`, uploads are validated, but every analysis
stops at the model-loading stage with **Model Unavailable**. This is intentional: no result is shown without a
validated checkpoint.

To deploy a trained model, set in `.env`:
```
MODEL_CHECKPOINT_PATH=/absolute/path/to/<run_id>.pt
```
and restart. The checkpoint must come from `ml.train_head` or `ml.finetune` (format `veritas-v3`, with stored metrics and calibration).

## 6. Data and experiments
* Dataset access steps: `python -m ml.download instructions` (see `docs/DATASET_REGISTRY.md`).
* Pipeline: `ml.prepare manifest` → `ml.prepare faces` → `ml.features` → `ml.train_head` / `ml.finetune` → `ml.report`.
* GPU runs: `notebooks/00…04` on Kaggle or Colab (see `docs/ml_pipeline.md`).
* Efficiency benchmarks: `python -m ml.benchmark --suite all`.

## 7. Maintenance
```bash
python manage.py purge_media
```
Deletes uploads older than `VIDEO_RETENTION_DAYS` and marks interrupted analyses as failed. Schedule it daily.

## Troubleshooting
| Symptom | Cause / fix |
|---|---|
| `ImproperlyConfigured: Set a strong DJANGO_SECRET_KEY` | `DEBUG` is False (the default) and no real key is set. Create `.env` as in step 2. |
| Login works locally over HTTP only with `DEBUG=True` | With `DEBUG=False`, cookies are `Secure`. Use HTTPS, or set `DJANGO_SECURE_COOKIES=False` for a local test. |
| Every analysis says "Model Unavailable" | No validated checkpoint configured (expected before training). |
| "Insufficient Facial Evidence" | Fewer than `MIN_FACE_RATIO` of the sampled frames had a usable face. |
| `ml.features` refuses to run | ImageNet weights could not be downloaded (offline). Caching random-weight features is refused on purpose. |
