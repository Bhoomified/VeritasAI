"""Dataset registry, manifests, integrity validation and leakage-safe partitioning.

Supported layouts
-----------------
ffpp     FaceForensics++ (Rössler et al., ICCV 2019). Official pair splits train/val/test.json
         (360/70/70 pairs) from github.com/ondyari/FaceForensics are used when available.
celebdf  Celeb-DF v2 (Li et al., CVPR 2020). Official 518-video List_of_testing_videos.txt.
dfdc     DFDC preview/sample (Dolhansky et al., 2020) – metadata.json with label/original.
folders  <root>/real/*.mp4 and <root>/fake/*.mp4 (custom / synthetic data).

Leakage rules (enforced by `check_leakage`, covered by tests)
-------------------------------------------------------------
* every identity/source a video involves (target AND source faces of a swap, the original
  video a fake was made from) is unioned into one group; a group lives in exactly one split;
* byte-identical files (same SHA-256) never appear in two splits;
* frames are never split – the unit of partitioning is the video.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import urllib.request
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
FFPP_METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
FFPP_SPLIT_URL = "https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/{}.json"
FFPP_SPLIT_SHA256 = {   # verified 2026-12-05
    "train": "e59386911255e6fb0a79a7808ec2210536b8c0474268342694c4bca766d1b347",
    "val": "b48cc511f66938e05356aaa9c67e150b1e3638c355db3d745225b0022884b36e",
    "test": "886f5a0da623c25820692e0d8dc33d197ddb1db527a7f1cfcb9bcbca60fe4f40",
}
MANIFEST_VERSION = 2


@dataclass
class VideoRecord:
    video_path: str
    label: int                      # 0 REAL, 1 FAKE
    group: str = ""                 # leakage group (filled by assign_groups)
    method: str = ""
    dataset: str = ""
    identities: str = ""            # '|'-joined identities/sources this video involves
    split: str = ""
    sha256: str = ""
    size_bytes: int = 0
    frames: int = 0
    fps: float = 0.0
    width: int = 0
    height: int = 0
    compression: str = ""
    readable: int = -1              # -1 unknown, 0 corrupt, 1 ok

    @classmethod
    def fieldnames(cls):
        return [f.name for f in fields(cls)]


# --------------------------------------------------------------------------- layouts
def _videos(folder):
    folder = Path(folder)
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in VIDEO_EXT) if folder.exists() else []


def load_ffpp_splits(split_dir=None, download=True) -> dict[str, str] | None:
    """Return {video_id: split} from the official FF++ pair lists (verified by SHA-256)."""
    out = {}
    for s in ("train", "val", "test"):
        data = None
        p = Path(split_dir) / f"{s}.json" if split_dir else None
        if p is not None and p.exists():
            data = p.read_bytes()
        elif download:
            try:
                data = urllib.request.urlopen(FFPP_SPLIT_URL.format(s), timeout=30).read()
                if p is not None:
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(data)
            except Exception:
                return None
        if data is None:
            return None
        if hashlib.sha256(data).hexdigest() != FFPP_SPLIT_SHA256[s]:
            raise ValueError(f"FF++ split file {s}.json does not match the verified SHA-256")
        for a, b in json.loads(data):
            out[a] = s
            out[b] = s
    return out


def rows_ffpp(root, comp="c23", methods=FFPP_METHODS) -> list[VideoRecord]:
    root, rows = Path(root), []
    for p in _videos(root / "original_sequences" / "youtube" / comp / "videos"):
        rows.append(VideoRecord(str(p), 0, method="original", dataset="ffpp", identities=p.stem, compression=comp))
    for m in methods or FFPP_METHODS:
        for p in _videos(root / "manipulated_sequences" / m / comp / "videos"):
            tgt, src = (p.stem.split("_") + [""])[:2]           # 000_003 -> target 000, source 003
            rows.append(VideoRecord(str(p), 1, method=m, dataset="ffpp",
                                    identities="|".join(x for x in (tgt, src) if x), compression=comp))
    return rows


def ffpp_official_split(rows, id_split: dict[str, str]):
    """Assign FF++ official splits; a fake TTT_SSS is kept only if TTT and SSS share a split
    (always true for official pairs)."""
    kept = []
    for r in rows:
        ids = r.identities.split("|")
        splits = {id_split.get(i) for i in ids}
        if len(splits) == 1 and None not in splits:
            r.split = splits.pop()
            kept.append(r)
    return kept


def rows_celebdf(root):
    root, rows = Path(root), []
    for sub, lab in (("Celeb-real", 0), ("YouTube-real", 0), ("Celeb-synthesis", 1)):
        for p in _videos(root / sub):
            if sub == "YouTube-real":
                ids = "yt_" + p.stem
            else:                                   # id0_0000 (real) / id0_id16_0000 (target_source_clip)
                ids = "|".join(t for t in p.stem.split("_") if t.startswith("id"))
            rows.append(VideoRecord(str(p), lab, method=sub, dataset="celebdf", identities=ids))
    test_list = root / "List_of_testing_videos.txt"
    official = None
    if test_list.exists():
        official = {line.split()[1] for line in test_list.read_text().splitlines() if line.strip()}
    return rows, official


def rows_dfdc(root):
    rows = []
    for meta in sorted(Path(root).rglob("metadata.json")):
        info = json.loads(meta.read_text())
        for name, m in info.items():
            p = meta.parent / name
            if p.exists():
                orig = (m.get("original") or name).rsplit(".", 1)[0]
                rows.append(VideoRecord(str(p), int(m["label"] == "FAKE"), method="dfdc", dataset="dfdc",
                                        identities=orig))
    return rows


def rows_folders(root, dataset="custom"):
    rows = []
    for sub, lab in (("real", 0), ("fake", 1)):
        for p in _videos(Path(root) / sub):
            # convention: <id>[+<id>...]_<anything>.mp4 – every person a video involves (e.g. target+source
            # of a face swap) is listed before the first "_", so all their videos share one split group
            ids = "|".join(i for i in p.stem.split("_")[0].split("+") if i)
            rows.append(VideoRecord(str(p), lab, method=sub, dataset=dataset, identities=ids))
    return rows


# --------------------------------------------------------------------------- grouping + splitting
class _UnionFind:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def assign_groups(rows):
    """Union every identity a video involves (and identical file hashes) into one group."""
    uf = _UnionFind()
    for r in rows:
        ids = [i for i in r.identities.split("|") if i] or [r.video_path]
        for i in ids[1:]:
            uf.union(ids[0], i)
        if r.sha256:
            uf.union(ids[0], "sha:" + r.sha256)
    for r in rows:
        ids = [i for i in r.identities.split("|") if i] or [r.video_path]
        r.group = uf.find(ids[0])
    return rows


def group_split(rows, val=0.15, test=0.15, seed=42):
    """Deterministic grouped split targeting the given VIDEO fractions (groups are atomic)."""
    by_group = defaultdict(list)
    for r in rows:
        by_group[r.group].append(r)
    groups = sorted(by_group)
    random.Random(seed).shuffle(groups)
    n = len(rows)
    targets = {"test": test * n, "val": val * n}
    counts = {"test": 0, "val": 0}
    for g in groups:
        s = "train"
        for name in ("test", "val"):
            if counts[name] + len(by_group[g]) / 2 <= targets[name]:
                s = name
                counts[name] += len(by_group[g])
                break
        for r in by_group[g]:
            r.split = s
    return rows


def balance(rows, ratio, seed=42):
    """Keep at most `ratio` fakes per real (per split; FF++ is 1 real : 4 fake). Stratified by
    method so every manipulation type stays represented."""
    real = [r for r in rows if r.label == 0]
    fake = [r for r in rows if r.label == 1]
    keep = int(len(real) * ratio)
    if keep >= len(fake):
        return rows
    by_m = defaultdict(list)
    for r in fake:
        by_m[r.method].append(r)
    rng = random.Random(seed)
    for v in by_m.values():
        rng.shuffle(v)
    out, i = [], 0
    while len(out) < keep:                      # round-robin across methods
        for m in sorted(by_m):
            if i < len(by_m[m]) and len(out) < keep:
                out.append(by_m[m][i])
        i += 1
    return real + out


# --------------------------------------------------------------------------- integrity
def probe(rec: VideoRecord, hash_files=True, decode_check=True):
    """Fill sha256/size/frames/fps/resolution and readability (decodes first + last frame)."""
    import cv2
    p = Path(rec.video_path)
    if not p.exists():
        rec.readable = 0
        return rec
    rec.size_bytes = p.stat().st_size
    if hash_files:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        rec.sha256 = h.hexdigest()
    cap = cv2.VideoCapture(str(p))
    ok = cap.isOpened()
    if ok:
        rec.frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        rec.fps = round(float(cap.get(cv2.CAP_PROP_FPS) or 0), 3)
        rec.width, rec.height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if decode_check:
            ok = cap.read()[0] and rec.frames > 0
            if ok and rec.frames > 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, rec.frames - 2))
                ok = cap.read()[0]
    cap.release()
    rec.readable = int(bool(ok))
    return rec


def check_leakage(rows) -> list[str]:
    """Return human-readable violations (empty list = no leakage)."""
    problems = []
    for key in ("group", "sha256"):
        where = defaultdict(set)
        for r in rows:
            v = getattr(r, key)
            if v:
                where[v].add(r.split)
        for v, s in where.items():
            if len(s) > 1:
                problems.append(f"{key} {v[:16]} appears in splits {sorted(s)}")
    ident = defaultdict(set)
    for r in rows:
        for i in filter(None, r.identities.split("|")):
            ident[i].add(r.split)
    problems += [f"identity {i} appears in splits {sorted(s)}" for i, s in ident.items() if len(s) > 1]
    return problems


def validate(rows) -> dict:
    labels_ok = all(r.label in (0, 1) for r in rows)
    dup = Counter(r.sha256 for r in rows if r.sha256)
    return {
        "n_videos": len(rows), "labels_valid": labels_ok,
        "corrupt": [r.video_path for r in rows if r.readable == 0],
        "duplicate_hashes": {h: c for h, c in dup.items() if c > 1},
        "leakage": check_leakage(rows),
    }


def statistics(rows) -> dict:
    st = {"by_split": {}, "by_method": dict(Counter(r.method for r in rows)),
          "compression": dict(Counter(r.compression or "unknown" for r in rows))}
    for s in sorted({r.split for r in rows}):
        rs = [r for r in rows if r.split == s]
        st["by_split"][s] = {"videos": len(rs), "real": sum(r.label == 0 for r in rs),
                             "fake": sum(r.label == 1 for r in rs), "groups": len({r.group for r in rs}),
                             "methods": dict(Counter(r.method for r in rs))}
    fr = [r.frames for r in rows if r.frames]
    if fr:
        st["frames"] = {"min": min(fr), "median": sorted(fr)[len(fr) // 2], "max": max(fr)}
    return st


# --------------------------------------------------------------------------- IO
def write_manifest(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=VideoRecord.fieldnames())
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))
    return path


def read_manifest(path) -> list[VideoRecord]:
    with open(path, newline="") as f:
        out = []
        for d in csv.DictReader(f):
            if d.get("label") not in {"0", "1"}:
                raise ValueError(f"{path}: label must be 0 (REAL) or 1 (FAKE), got {d.get('label')!r}")
            kw = {}
            for fl in fields(VideoRecord):        # annotations are strings (PEP 563)
                v = d.get(fl.name)
                if v is None or v == "":
                    continue
                kw[fl.name] = int(float(v)) if fl.type == "int" else float(v) if fl.type == "float" else v
            out.append(VideoRecord(**kw))
    return out


def manifest_digest(rows) -> str:
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda r: r.video_path):
        h.update(f"{r.video_path}|{r.label}|{r.split}|{r.sha256}\n".encode())
    return h.hexdigest()[:16]


@dataclass
class DatasetReport:
    dataset: str
    layout: str
    root: str
    manifest_version: int = MANIFEST_VERSION
    split_protocol: str = ""
    digest: str = ""
    validation: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
