"""WildDeepfake (Zi et al., ACM MM 2020) -> VeritasAI face-strip cache, streamed archive by archive.

The dataset is distributed by its authors on Hugging Face (``xingjunm/WildDeepfake``, Apache-2.0, not
gated) as 1,120 tar archives (named ``*.tar.gz`` but stored uncompressed). Each archive is one source
video ``<id>/<real|fake>/<sequence>/<frame>.png`` containing one or more face sequences that the
authors already cropped to 224x224. There are no raw videos, so this module replaces
``ml.prepare manifest`` + ``ml.prepare faces`` for this dataset:

  python -m ml.wilddeepfake index  --out data/wilddeepfake            # file list + LFS SHA-256 (HF API)
  python -m ml.wilddeepfake build  --data data/wilddeepfake --faces faces/wilddeepfake --raw /tmp/wdf

``build`` downloads one archive at a time, checks its SHA-256 against the LFS pointer, samples
``--frames`` frames uniformly over each sequence, writes the same JPEG strip + JSON side file that
``ml.prepare faces`` writes, then deletes the archive (the full dataset is 72.8 GB). It is resumable.
``split`` then writes the manifests and index CSVs:

* unit of analysis = one face sequence; leakage group = the source video (archive id);
* test = the authors' official test split (evaluated once, after everything is frozen);
* val  = a grouped 15 % of the official train split (seeded), used for all selection/calibration.

Geometry: YuNet boxes on the provided crops cover ~0.97 of the side (measured on a sample), so the
crops correspond to ``margin = 1.0`` in ``ml.faces``. The cache records ``margin = 1.0`` and inference
reads it from the checkpoint, so uploaded videos are cropped the same way.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import subprocess
import tarfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import datasets as D

REPO = "xingjunm/WildDeepfake"
API = f"https://huggingface.co/api/datasets/{REPO}?blobs=true"
RESOLVE = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
DETECTOR = "provided:wilddeepfake"
SPLITS = {"real_train": (0, "train"), "fake_train": (1, "train"), "real_test": (0, "test"), "fake_test": (1, "test")}


def cache_config():
    """PreprocessConfig describing the provided crops (hashed into the cache directory name)."""
    from .faces import PreprocessConfig
    return PreprocessConfig(num_frames=16, size=224, margin=1.0, detector=DETECTOR)


# ------------------------------------------------------------------ index
def parse_listing(listing: dict) -> list[dict]:
    """HF API JSON -> [{path, folder, archive_id, label, official_split, size, sha256}]."""
    out = []
    for s in listing.get("siblings", []):
        p = s["rfilename"]
        parts = p.split("/")
        if len(parts) != 3 or not p.endswith(".tar.gz") or parts[1] not in SPLITS:
            continue
        label, split = SPLITS[parts[1]]
        lfs = s.get("lfs") or {}
        out.append({"path": p, "folder": parts[1], "archive_id": parts[2][: -len(".tar.gz")], "label": label,
                    "official_split": split, "size": int(s.get("size") or lfs.get("size") or 0),
                    "sha256": lfs.get("sha256", "")})
    return sorted(out, key=lambda r: (r["folder"], int(r["archive_id"]) if r["archive_id"].isdigit() else 0))


def cmd_index(a):
    import urllib.request
    with urllib.request.urlopen(API, timeout=60) as r:
        listing = json.load(r)
    files = parse_listing(listing)
    if not files:
        raise SystemExit("No archives found in the Hugging Face listing.")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"repo": REPO, "revision": listing.get("sha"), "last_modified": listing.get("lastModified"),
            "license": (listing.get("cardData") or {}).get("license"), "gated": listing.get("gated"),
            "n_archives": len(files), "total_bytes": sum(f["size"] for f in files), "files": files}
    (out / "archives.json").write_text(json.dumps(meta, indent=1))
    by = defaultdict(int)
    for f in files:
        by[f["folder"]] += f["size"]
    print(json.dumps({k: round(v / 1e9, 2) for k, v in by.items()}), f"revision={meta['revision']}")


# ------------------------------------------------------------------ archive -> strips
def sample_indices(n: int, k: int) -> list[int]:
    """k indices spread uniformly over n items (same rule as ml.faces.read_frames for videos)."""
    if n <= 0:
        return []
    if n <= k:
        return list(range(n))
    return [int(round(x)) for x in np.linspace(0, n - 1, k)]


def _frame_key(name: str):
    stem = Path(name).stem
    return (0, int(stem)) if stem.isdigit() else (1, stem)


def sequences_in_tar(tf: tarfile.TarFile) -> dict[tuple[str, str, str], list[tarfile.TarInfo]]:
    """{(video_id, cls, seq_id): [png members sorted by frame number]}."""
    seqs = defaultdict(list)
    for m in tf.getmembers():
        if not m.isfile() or not m.name.lower().endswith(".png"):
            continue
        parts = [p for p in Path(m.name).parts if p not in (".", "")]
        if len(parts) < 4 or parts[-3] not in ("real", "fake"):
            continue
        seqs[(parts[-4], parts[-3], parts[-2])].append(m)
    for v in seqs.values():
        v.sort(key=lambda m: _frame_key(m.name))
    return dict(seqs)


def uid_for(folder: str, archive_id: str, seq: str) -> str:
    return hashlib.sha1(f"wilddeepfake/{folder}/{archive_id}/{seq}".encode()).hexdigest()[:16]


def process_tar(tar_path, entry: dict, out_dir: Path, cfg) -> list[dict]:
    """Write one strip + JSON per face sequence of an archive; return their index rows."""
    import cv2
    from .faces import save_strip, sharpness
    rows = []
    with tarfile.open(tar_path, "r:*") as tf:
        for (vid, cls, seq), members in sorted(sequences_in_tar(tf).items()):
            want = 1 if cls == "fake" else 0
            if want != entry["label"]:
                raise ValueError(f"{entry['path']}: class folder '{cls}' contradicts {entry['folder']}")
            idx = sample_indices(len(members), cfg.num_frames)
            faces = []
            for i in idx:
                buf = np.frombuffer(tf.extractfile(members[i]).read(), np.uint8)
                img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if img is None:
                    raise ValueError(f"undecodable frame {members[i].name} in {entry['path']}")
                if img.shape[:2] != (cfg.size, cfg.size):
                    img = cv2.resize(img, (cfg.size, cfg.size), interpolation=cv2.INTER_AREA)
                faces.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            faces = np.stack(faces)
            mask = np.ones(len(faces), dtype=bool)
            if len(faces) < cfg.num_frames:           # short sequence: repeat last, mark padding unusable
                k = cfg.num_frames - len(faces)
                faces = np.concatenate([faces, np.repeat(faces[-1:], k, 0)])
                mask = np.concatenate([mask, np.zeros(k, dtype=bool)])
            uid = uid_for(entry["folder"], entry["archive_id"], seq)
            save_strip(faces, out_dir / f"{uid}.jpg", cfg.jpeg_quality)
            info = {"detector": DETECTOR, "face_ratio": round(float(mask.mean()), 4), "frames": int(len(mask)),
                    "usable_frames": int(mask.sum()), "sequence_length": len(members),
                    "frame_numbers": [Path(members[i].name).stem for i in idx],
                    "median_sharpness": float(np.median([sharpness(f) for f in faces[mask]])),
                    "mask": mask.astype(int).tolist(), "config_digest": cfg.digest(),
                    "source": f"{REPO}/{entry['path']}#{vid}/{cls}/{seq}"}
            (out_dir / f"{uid}.json").write_text(json.dumps(info))
            rows.append({"uid": uid, "label": entry["label"], "group": f"wdf-{entry['official_split']}-{entry['archive_id']}",
                         "method": "wild" if entry["label"] else "", "face_ratio": f"{info['face_ratio']:.3f}",
                         "mask": "".join(map(str, info["mask"])), "detector": DETECTOR,
                         "video_path": info["source"], "official_split": entry["official_split"],
                         "archive": entry["path"], "frames": len(members)})
    return rows


def sha256_file(path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def download(entry: dict, raw_dir: Path, retries=4) -> Path:
    dst = raw_dir / entry["path"].replace("/", "__").replace(".tar.gz", ".tar")
    for attempt in range(retries):
        r = subprocess.run(["curl", "-sSfL", "--retry", "3", "-C", "-", "-o", str(dst), RESOLVE + entry["path"]],
                           capture_output=True, text=True)
        if r.returncode in (0, 33) and dst.exists() and dst.stat().st_size == entry["size"]:
            if not entry["sha256"] or sha256_file(dst) == entry["sha256"]:
                return dst
            dst.unlink()                               # corrupt: restart from scratch
        time.sleep(2 ** attempt)
    raise OSError(f"download failed for {entry['path']}: {r.stderr.strip()[:200]}")


def cmd_build(a):
    meta = json.loads((Path(a.data) / "archives.json").read_text())
    cfg = cache_config()
    out = Path(a.faces) / cfg.digest()
    out.mkdir(parents=True, exist_ok=True)
    (out / "preprocess.json").write_text(json.dumps({
        "preprocess": asdict(cfg), "digest": cfg.digest(), "yunet_path": None,
        "source": f"{REPO}@{meta.get('revision')} provided 224x224 face crops; frames sampled uniformly per sequence",
        "inference_note": "inference crops uploads with YuNet at margin 1.0 to match these crops"}, indent=1))
    raw = Path(a.raw)
    raw.mkdir(parents=True, exist_ok=True)
    done_path = out / "wilddeepfake_rows.jsonl"
    done = set()
    if done_path.exists():
        done = {json.loads(l)["archive"] for l in done_path.read_text().splitlines() if l.strip()}
    todo = [f for f in meta["files"] if f["path"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(done)} archives already processed, {len(todo)} to go ({sum(f['size'] for f in todo) / 1e9:.1f} GB)")

    def job(entry):
        p = download(entry, raw)
        try:
            return entry, process_tar(p, entry, out, cfg)
        finally:
            p.unlink(missing_ok=True)

    t0, n, nbytes = time.time(), 0, 0
    with ThreadPoolExecutor(a.workers) as ex, open(done_path, "a") as log:
        for entry, rows in ex.map(job, todo):
            if not rows:                               # archive with no sequences: record so it is not retried
                rows = [{"archive": entry["path"], "empty": True}]
            for r in rows:
                log.write(json.dumps(r) + "\n")
            log.flush()
            n += 1
            nbytes += entry["size"]
            if n % 20 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"{n}/{len(todo)} archives, {nbytes / 1e9:.1f} GB, {nbytes / el / 1e6:.1f} MB/s", flush=True)


# ------------------------------------------------------------------ manifests / index CSVs
INDEX_FIELDS = ["uid", "label", "group", "method", "face_ratio", "mask", "detector", "video_path"]


def make_splits(rows: list[dict], val: float, seed: int) -> list[D.VideoRecord]:
    recs = []
    for r in rows:
        recs.append(D.VideoRecord(video_path=r["video_path"], label=int(r["label"]), group=r["group"],
                                  method=r["method"], dataset="wilddeepfake", identities=r["group"],
                                  split=r["official_split"], frames=int(r["frames"]), width=224, height=224,
                                  compression="png-crops", readable=1))
    train = [x for x in recs if x.split == "train"]
    D.group_split(train, val=val, test=0.0, seed=seed)        # val carved out of official train only
    return recs


def cmd_split(a):
    out = Path(a.faces)
    from .prepare import faces_dir
    fdir = faces_dir(out)
    rows = [json.loads(l) for l in (fdir / "wilddeepfake_rows.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if not r.get("empty")]
    short = [r for r in rows if float(r["face_ratio"]) < a.min_face_ratio]   # same rule as ml.prepare faces
    rows = [r for r in rows if float(r["face_ratio"]) >= a.min_face_ratio]
    meta = json.loads((Path(a.data) / "archives.json").read_text())
    processed = {r["archive"] for r in rows}
    missing = [f["path"] for f in meta["files"] if f["path"] not in processed]
    recs = make_splits(rows, a.val, a.seed)
    by_path = {r["video_path"]: r for r in rows}
    val = D.validate(recs)
    if val["leakage"]:
        raise SystemExit("LEAKAGE DETECTED:\n" + "\n".join(val["leakage"][:20]))
    data = Path(a.data)
    D.write_manifest(recs, data / "all.csv")
    for s in ("train", "val", "test"):
        rs = [x for x in recs if x.split == s]
        D.write_manifest(rs, data / f"{s}.csv")
        with open(fdir / f"wilddeepfake_{s}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=INDEX_FIELDS, extrasaction="ignore")
            w.writeheader()
            for x in rs:
                w.writerow(by_path[x.video_path])
    notes = ["unit = provided face sequence; group = source video archive (official split is by video)",
             "faces were cropped by the dataset authors (not YuNet); geometry matches margin 1.0",
             f"val = grouped {a.val:.2f} of official train, seed {a.seed}; test = official test split"]
    if short:
        notes.append(f"{len(short)} sequences shorter than {a.min_face_ratio:.0%} of {cache_config().num_frames} frames "
                     f"excluded (face ratio rule of ml.prepare faces)")
    if missing:
        notes.append(f"{len(missing)} archives not processed: {missing[:5]}")
    rep = D.DatasetReport("wilddeepfake", "wilddeepfake", f"hf://{REPO}@{meta.get('revision')}",
                          split_protocol=notes[2], digest=D.manifest_digest(recs), validation=val,
                          stats=D.statistics(recs), notes=notes)
    (data / "report.json").write_text(json.dumps(asdict(rep), indent=1))
    print(json.dumps(rep.stats["by_split"], indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("index")
    i.add_argument("--out", default="data/wilddeepfake")
    b = sub.add_parser("build")
    b.add_argument("--data", default="data/wilddeepfake")
    b.add_argument("--faces", default="faces/wilddeepfake")
    b.add_argument("--raw", default=os.path.join(os.environ.get("TMPDIR", "/tmp"), "wilddeepfake_raw"))
    b.add_argument("--workers", type=int, default=3)
    b.add_argument("--limit", type=int, default=0, help="process only N archives (smoke test)")
    s = sub.add_parser("split")
    s.add_argument("--data", default="data/wilddeepfake")
    s.add_argument("--faces", default="faces/wilddeepfake")
    s.add_argument("--val", type=float, default=0.15)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--min-face-ratio", type=float, default=0.5)
    a = ap.parse_args()
    {"index": cmd_index, "build": cmd_build, "split": cmd_split}[a.cmd](a)
