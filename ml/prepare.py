"""Step 1 – build manifests (identity-safe splits) and extract face strips ONCE.

  python -m ml.prepare manifest --layout ffpp    --root /data/FF++    --out data/ffpp
  python -m ml.prepare manifest --layout celebdf --root /data/CelebDF --out data/celebdf --test-only
  python -m ml.prepare manifest --layout dfdc    --root /data/dfdc    --out data/dfdc
  python -m ml.prepare manifest --layout folders --root /data/mine    --out data/mine   (real/ & fake/)
  python -m ml.prepare faces --csv data/ffpp/train.csv data/ffpp/val.csv data/ffpp/test.csv --out faces/ffpp

`manifest` writes <out>/{train,val,test}.csv (+ all.csv) and <out>/report.json (integrity,
duplicates, leakage check, class distribution). It FAILS if leakage is detected.

`faces` writes faces/<name>/<config-digest>/<uid>.jpg (T face crops in one JPEG strip),
<uid>.json (detector actually used, per-frame usable-face mask, quality), an index CSV per
split and preprocess.json. Changing frames/detector/margin changes the digest, so stale
caches can never be reused by accident.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

from . import datasets as D


# ---------------------------------------------------------------- manifests
def build_manifest(a) -> D.DatasetReport:
    notes, official = [], None
    if a.layout == "ffpp":
        rows = D.rows_ffpp(a.root, a.compression, a.methods)
    elif a.layout == "celebdf":
        rows, official = D.rows_celebdf(a.root)
    elif a.layout == "dfdc":
        rows = D.rows_dfdc(a.root)
        notes.append("DFDC sample has no identity labels; groups use the `original` source video "
                     "(fakes share a group with their source). Different videos of the same actor "
                     "may still fall in different splits – documented limitation.")
    else:
        rows = D.rows_folders(a.root, a.dataset or "custom")
    if not rows:
        raise SystemExit("No videos found – check --root and --layout.")

    if not a.no_probe:
        workers = max(1, a.workers)
        with Pool(workers) as pool:
            rows = pool.map(D.probe, rows, chunksize=8)
        bad = [r for r in rows if r.readable == 0]
        if bad:
            notes.append(f"{len(bad)} unreadable/corrupt videos excluded")
        rows = [r for r in rows if r.readable != 0]
    D.assign_groups(rows)

    protocol = ""
    if a.test_only:
        if official is not None:
            rows = [r for r in rows if f"{Path(r.video_path).parent.name}/{Path(r.video_path).name}" in official]
            protocol = f"Celeb-DF v2 official test list ({len(official)} entries)"
        else:
            protocol = "all videos (no official list found)"
        for r in rows:
            r.split = "test"
    elif a.layout == "ffpp" and not a.custom_split:
        id_split = D.load_ffpp_splits(Path(a.out) / "ffpp_splits", download=True)
        if id_split is None:
            raise SystemExit("Official FF++ split files unavailable; pass --custom-split to use a grouped 70/15/15 split.")
        rows = D.ffpp_official_split(rows, id_split)
        protocol = "FF++ official pair split (360/70/70 pairs)"
    else:
        D.group_split(rows, a.val, a.test, a.seed)
        protocol = f"grouped split {1 - a.val - a.test:.2f}/{a.val:.2f}/{a.test:.2f} seed={a.seed} (union-find identity groups)"

    if a.fake_ratio:
        out_rows = []
        for s in ("train", "val", "test"):
            rs = [r for r in rows if r.split == s]
            # official evaluation sets are never rebalanced unless explicitly requested
            if s == "test" and a.test_only and not a.balance_test:
                out_rows += rs
            else:
                out_rows += D.balance(rs, a.fake_ratio, a.seed)
        rows = out_rows
        notes.append(f"fakes capped at {a.fake_ratio}x reals per split (method-stratified)")
    if a.limit:
        tr = [r for r in rows if r.split == "train"]
        random.Random(a.seed).shuffle(tr)
        keep = set(id(r) for r in tr[: a.limit])
        rows = [r for r in rows if r.split != "train" or id(r) in keep]
        notes.append(f"train capped at {a.limit} videos (development subset – NOT a benchmark result)")

    val = D.validate(rows)
    out = Path(a.out)
    D.write_manifest(rows, out / "all.csv")
    for s in ("train", "val", "test"):
        rs = [r for r in rows if r.split == s]
        if rs:
            D.write_manifest(rs, out / f"{s}.csv")
    rep = D.DatasetReport(a.dataset or a.layout, a.layout, str(a.root), split_protocol=protocol,
                          digest=D.manifest_digest(rows), validation=val, stats=D.statistics(rows), notes=notes)
    (out / "report.json").write_text(json.dumps(asdict(rep), indent=1))
    print(json.dumps(rep.stats["by_split"], indent=1))
    if val["leakage"]:
        raise SystemExit("LEAKAGE DETECTED:\n" + "\n".join(val["leakage"][:20]))
    return rep


# ---------------------------------------------------------------- face extraction
_CROPPER = None
_CFG = None


def _init(cfg_dict, yunet):
    global _CROPPER, _CFG
    import cv2
    cv2.setNumThreads(1)
    from .faces import FaceCropper, PreprocessConfig
    _CFG = PreprocessConfig(**cfg_dict)
    _CROPPER = FaceCropper(model_path=yunet, config=_CFG)


def _work(job):
    from .faces import extract_face_track, save_strip
    path, out = job
    side = Path(out).with_suffix(".json")
    if Path(out).exists() and side.exists():            # resume support
        return path, json.loads(side.read_text()), True
    try:
        tr = extract_face_track(path, _CROPPER, _CFG)
        save_strip(tr.faces, out, _CFG.jpeg_quality)
        info = tr.summary()
        side.write_text(json.dumps(info))
        return path, info, True
    except Exception as e:                               # corrupt video: recorded, not fatal
        return path, {"error": str(e)}, False


def faces_dir(root, digest: str | None = None) -> Path:
    """Resolve faces/<name>/ to its config-hashed sub-directory (used by notebooks and features).
    With several preprocessing configs present, pass `digest` explicitly: picking one silently
    could mix caches built with different settings."""
    root = Path(root)
    if digest:
        d = root / digest
        if not (d / "preprocess.json").exists():
            raise FileNotFoundError(f"{d} is not a face cache")
        return d
    found = sorted(p.parent for p in root.glob("*/preprocess.json"))
    if len(found) != 1:
        raise FileNotFoundError(f"expected exactly one face cache under {root}, found {[p.name for p in found]}; pass digest=")
    return found[0]


def video_uid(row) -> str:
    """Content-addressed if the manifest has a SHA-256, else path-addressed."""
    if row.get("sha256"):
        return row["sha256"][:16]
    return hashlib.sha1(row["video_path"].encode()).hexdigest()[:16]


def cmd_faces(a):
    from .faces import PreprocessConfig, download_yunet
    try:
        yunet = str(download_yunet())
    except Exception as e:
        yunet = None
        print("WARNING:", e)
    cfg = PreprocessConfig(num_frames=a.frames, size=a.size, margin=a.margin,
                           detector="yunet" if yunet and not a.haar else "haar")
    out = Path(a.out) / cfg.digest()
    out.mkdir(parents=True, exist_ok=True)
    meta = {"preprocess": asdict(cfg), "digest": cfg.digest(), "yunet_path": yunet}
    (out / "preprocess.json").write_text(json.dumps(meta, indent=1))
    for csv_path in a.csv:
        rows = list(csv.DictReader(open(csv_path)))
        for r in rows:
            r["uid"] = video_uid(r)
        jobs = [(r["video_path"], str(out / f"{r['uid']}.jpg")) for r in rows]
        with Pool(a.workers, _init, (asdict(cfg), yunet)) as pool:
            res = {p: (info, ok) for p, info, ok in pool.imap_unordered(_work, jobs, chunksize=2)}
        idx = out / f"{Path(csv_path).parent.name}_{Path(csv_path).stem}.csv"
        kept, dets = 0, {}
        with open(idx, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["uid", "label", "group", "method", "face_ratio", "mask", "detector", "video_path"])
            for r in rows:
                info, ok = res[r["video_path"]]
                if not ok:
                    continue
                dets[info["detector"]] = dets.get(info["detector"], 0) + 1
                if info["face_ratio"] >= a.min_face_ratio:
                    w.writerow([r["uid"], r["label"], r.get("group", ""), r.get("method", ""),
                                f"{info['face_ratio']:.3f}", "".join(map(str, info["mask"])),
                                info["detector"], r["video_path"]])
                    kept += 1
        failed = sum(not ok for _, ok in res.values())
        print(f"{idx}: kept {kept}/{len(rows)} (failed {failed}); detectors used: {dets}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--layout", choices=["ffpp", "celebdf", "dfdc", "folders"], required=True)
    m.add_argument("--root", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--dataset", default="")
    m.add_argument("--compression", default="c23")
    m.add_argument("--methods", nargs="*", default=list(D.FFPP_METHODS))
    m.add_argument("--val", type=float, default=0.15)
    m.add_argument("--test", type=float, default=0.15)
    m.add_argument("--custom-split", action="store_true", help="FF++: grouped split instead of the official one")
    m.add_argument("--fake-ratio", type=float, default=1.0, help="max fake per real (0 = keep all)")
    m.add_argument("--balance-test", action="store_true", help="also rebalance an official test list")
    m.add_argument("--limit", type=int, default=0, help="cap #train videos (development only)")
    m.add_argument("--test-only", action="store_true")
    m.add_argument("--no-probe", action="store_true", help="skip hashing/decoding checks")
    m.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 2))
    m.add_argument("--seed", type=int, default=42)
    f = sub.add_parser("faces")
    f.add_argument("--csv", nargs="+", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--frames", type=int, default=16)
    f.add_argument("--size", type=int, default=224)
    f.add_argument("--margin", type=float, default=1.3)
    f.add_argument("--haar", action="store_true", help="force the Haar fallback (ablation)")
    f.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 2))
    f.add_argument("--min-face-ratio", type=float, default=0.5)
    a = ap.parse_args()
    build_manifest(a) if a.cmd == "manifest" else cmd_faces(a)
