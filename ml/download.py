"""Dataset acquisition helpers. Nothing here bypasses access controls.

  python -m ml.download dfdc-sample --out datasets/dfdc_sample      # Kaggle API, resumable
  python -m ml.download ffpp-splits --out data/ffpp/ffpp_splits     # official split JSONs (SHA-256 verified)
  python -m ml.download instructions                                # FF++ / Celeb-DF access steps

DFDC: requires a Kaggle account that has ACCEPTED the "Deepfake Detection Challenge"
competition rules. Authentication comes from ~/.kaggle/kaggle.json (KAGGLE_USERNAME /
KAGGLE_KEY) or from an HTTPS proxy that injects credentials.
FaceForensics++ and Celeb-DF v2 are distributed only after the owners approve a request
form; see `instructions`.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

KAGGLE_API = "https://www.kaggle.com/api/v1"
DFDC = "deepfake-detection-challenge"

INSTRUCTIONS = """
FaceForensics++ (c23)  — https://github.com/ondyari/FaceForensics#access
  1. Fill in the Google form linked in the README (name, institution, e-mail, agreement to the
     FaceForensics Terms of Use – research only, no redistribution).
  2. You receive a download script by e-mail. Run, e.g.:
       python download-FaceForensics.py <OUT> -d original    -c c23 -t videos
       python download-FaceForensics.py <OUT> -d Deepfakes   -c c23 -t videos
       (repeat for Face2Face FaceSwap NeuralTextures)
  3. python -m ml.prepare manifest --layout ffpp --root <OUT> --out data/ffpp
  Approx. size (c23, 5 subsets, videos only): ~10 GB.

Celeb-DF v2 — https://github.com/yuezunli/celeb-deepfakeforensics
  1. Complete the request form in the README (research use agreement).
  2. Download the archive; keep Celeb-real/, YouTube-real/, Celeb-synthesis/ and
     List_of_testing_videos.txt (518 official test videos).
  3. python -m ml.prepare manifest --layout celebdf --root <DIR> --out data/celebdf --test-only --fake-ratio 0

DFDC sample — https://www.kaggle.com/competitions/deepfake-detection-challenge/data
  1. Log in to Kaggle and click "Join/Accept rules" on the competition page.
  2. python -m ml.download dfdc-sample --out datasets/dfdc_sample
  3. python -m ml.prepare manifest --layout dfdc --root datasets/dfdc_sample --out data/dfdc
"""


def _auth_header():
    user, key = os.getenv("KAGGLE_USERNAME"), os.getenv("KAGGLE_KEY")
    cfg = Path.home() / ".kaggle" / "kaggle.json"
    if not (user and key) and cfg.exists():
        d = json.loads(cfg.read_text())
        user, key = d.get("username"), d.get("key")
    if user and key:
        return {"Authorization": "Basic " + base64.b64encode(f"{user}:{key}".encode()).decode()}
    return {}   # may still work when a proxy injects credentials


def _get(url, headers=None, timeout=60):
    req = urllib.request.Request(url, headers={**_auth_header(), **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def list_competition_files(comp=DFDC, prefix="train_sample_videos/"):
    files, token = [], ""
    while True:
        q = urllib.parse.urlencode({"pageToken": token, "pageSize": 200}) if token else "pageSize=200"
        d = json.load(_get(f"{KAGGLE_API}/competitions/data/list/{comp}?{q}"))
        for f in d.get("files", []):
            if f["name"].startswith(prefix):
                files.append(f)
        token = d.get("nextPageToken")
        if not token:
            return files


def download_file(comp, name, dest: Path, expected_size=None, retries=4):
    """Resumable download with HTTP Range and retry/backoff."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_size and dest.stat().st_size == int(expected_size):
        return "cached"
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            start = part.stat().st_size if part.exists() else 0
            url = f"{KAGGLE_API}/competitions/data/download/{comp}/{urllib.parse.quote(name, safe='')}"
            with _get(url, {"Range": f"bytes={start}-"} if start else None, timeout=300) as r, open(part, "ab") as f:
                if start and r.status != 206:      # server ignored Range: restart
                    f.truncate(0)
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            part.replace(dest)
            return "downloaded"
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise SystemExit(f"Kaggle refused access ({e.code}). Check credentials and that the "
                                 f"competition rules were accepted for {comp}.") from e
            time.sleep(2 ** attempt)
        except OSError:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"failed to download {name}")


def cmd_dfdc(a):
    files = list_competition_files(DFDC, "train_sample_videos/")
    if not files:
        raise SystemExit("No train_sample_videos files listed (rules not accepted?)")
    out = Path(a.out)
    for i, f in enumerate(sorted(files, key=lambda f: f["name"])):
        status = download_file(DFDC, f["name"], out / f["name"].split("/", 1)[1], f.get("totalBytes"))
        print(f"[{i + 1}/{len(files)}] {status} {f['name']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("dfdc-sample")
    s.add_argument("--out", default="datasets/dfdc_sample")
    s = sub.add_parser("ffpp-splits")
    s.add_argument("--out", default="data/ffpp/ffpp_splits")
    sub.add_parser("instructions")
    a = ap.parse_args()
    if a.cmd == "dfdc-sample":
        cmd_dfdc(a)
    elif a.cmd == "ffpp-splits":
        from .datasets import load_ffpp_splits
        m = load_ffpp_splits(a.out, download=True)
        print("FF++ official split ids:", None if m is None else {s: sum(v == s for v in m.values()) for s in ("train", "val", "test")})
    else:
        print(INSTRUCTIONS)
