"""Step 2 (approaches A-frozen, B & C) – run a FROZEN backbone once over every face strip and cache.

  python -m ml.features --faces faces/ffpp/<digest> --index faces/ffpp/<digest>/ffpp_train.csv \
        faces/ffpp/<digest>/ffpp_val.csv faces/ffpp/<digest>/ffpp_test.csv --backbone efficientnet_b0 \
        --out feats/ffpp_effb0

Produces, per split, <out>/<split>.npz with
    rgb  [V,T,D] float16   backbone features
    freq [V,T,F] float16   frequency descriptors (F = 64, or 68 with --freq-extras)
    mask [V,T]   bool      usable-face mask from preprocessing
    y [V], uid [V], group [V], method [V]
plus <out>/meta.json (cache version, backbone, ImageNet weights flag, preprocessing digest,
feature dims, per-split counts, sha256 of each npz, throughput) and <out>/backbone.pt.
A split whose npz already exists with a matching meta entry is skipped (resumable).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .evalutils import pick_device
from .faces import FREQ_EXTRA, freq_features, load_strip
from .nets import Backbone

CACHE_VERSION = 2


class Strips(Dataset):
    def __init__(self, faces_dir, index_csv, size, freq_extras=False):
        self.dir, self.size, self.extras = Path(faces_dir), size, freq_extras
        self.rows = list(csv.DictReader(open(index_csv)))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        faces = load_strip(self.dir / f"{r['uid']}.jpg", self.size)            # [T,S,S,3] uint8
        T = faces.shape[0]
        m = r.get("mask") or "1" * T
        mask = torch.tensor([c == "1" for c in m[:T]] + [False] * max(0, T - len(m)))
        return (torch.from_numpy(faces).permute(0, 3, 1, 2), torch.from_numpy(freq_features(faces, extras=self.extras)),
                mask, int(r["label"]), r["uid"], r.get("group", ""), r.get("method", ""))


@torch.no_grad()
def extract(faces_dir, index_csv, backbone, device, size=224, bs=16, workers=2, tta=False, freq_extras=False):
    ds = Strips(faces_dir, index_csv, size, freq_extras)
    dl = DataLoader(ds, batch_size=bs, num_workers=workers, pin_memory=device.type == "cuda")
    rgb, frq, msk, ys, uids, grp, meth = [], [], [], [], [], [], []
    amp = device.type == "cuda"
    t0, frames = time.perf_counter(), 0
    for x, fq, m, y, u, g, me in dl:
        B, T = x.shape[:2]
        x = x.flatten(0, 1).to(device, non_blocking=True).float().div_(255).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            f = backbone(x)
            if tta:
                f = (f + backbone(torch.flip(x, dims=[3]))) / 2
        rgb.append(f.float().view(B, T, -1).cpu().half())
        frq.append(fq.half())
        msk.append(m)
        ys += y.tolist()
        uids += list(u)
        grp += list(g)
        meth += list(me)
        frames += B * T
    dt = time.perf_counter() - t0
    return dict(rgb=torch.cat(rgb).numpy(), freq=torch.cat(frq).numpy(), mask=torch.cat(msk).numpy(),
                y=np.array(ys), uid=np.array(uids), group=np.array(grp), method=np.array(meth)), frames / max(dt, 1e-9)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def validate_cache(feats_dir, splits=("train", "val", "test")) -> dict:
    """Raise if a cached split is missing, corrupt or inconsistent with meta.json."""
    feats_dir = Path(feats_dir)
    meta = json.loads((feats_dir / "meta.json").read_text())
    if meta.get("cache_version") != CACHE_VERSION:
        raise ValueError(f"{feats_dir}: cache version {meta.get('cache_version')} != {CACHE_VERSION}")
    for s in splits:
        info = meta["splits"].get(s)
        p = feats_dir / f"{s}.npz"
        if info is None or not p.exists():
            raise FileNotFoundError(f"{feats_dir}: split {s} missing")
        if sha256(p) != info["sha256"]:
            raise ValueError(f"{p}: checksum mismatch (corrupt or modified cache)")
        d = np.load(p)
        if d["rgb"].shape[-1] != meta["feature_dim"] or d["freq"].shape[-1] != meta["freq_dim"]:
            raise ValueError(f"{p}: feature dims do not match meta.json")
    return meta


def load_split(path, dtype=np.float32):
    """Load one cached split as torch tensors (rgb, freq, mask, y)."""
    d = np.load(path)
    T = d["rgb"].shape[1]
    mask = d["mask"] if "mask" in d.files else np.ones(d["rgb"].shape[:2], dtype=bool)
    return (torch.from_numpy(d["rgb"].astype(dtype)), torch.from_numpy(d["freq"].astype(dtype)),
            torch.from_numpy(mask[:, :T].astype(bool)), torch.from_numpy(d["y"].astype(dtype)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--faces", required=True)
    ap.add_argument("--index", nargs="+", required=True)
    ap.add_argument("--backbone", default="efficientnet_b0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--freq-extras", action="store_true", help="append 4 band descriptors (F=68)")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    dev = pick_device(a.device)
    bb = Backbone(a.backbone, pretrained=True).to(dev).eval().to(memory_format=torch.channels_last)
    if not bb.pretrained:
        raise SystemExit("ImageNet weights unavailable (VERITAS_OFFLINE set or download blocked): refusing to cache "
                         "features from a randomly initialised backbone.")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta_p = out / "meta.json"
    pre = Path(a.faces) / "preprocess.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {
        "cache_version": CACHE_VERSION, "backbone": a.backbone, "imagenet_weights": True,
        "feature_dim": bb.dim, "freq_dim": 64 + (FREQ_EXTRA if a.freq_extras else 0),
        "freq_extras": a.freq_extras, "tta": a.tta, "img_size": a.size, "dtype": "float16",
        "preprocess": json.loads(pre.read_text()) if pre.exists() else None, "splits": {}}
    if meta["backbone"] != a.backbone or meta["freq_extras"] != a.freq_extras:
        raise SystemExit(f"{out} already holds a different cache configuration; use a new --out")
    torch.save({"name": a.backbone, "state": {k: v.cpu() for k, v in bb.state_dict().items()}}, out / "backbone.pt")
    for idx in a.index:
        split = Path(idx).stem.split("_")[-1]                                         # ffpp_train.csv -> train
        p = out / f"{split}.npz"
        if p.exists() and split in meta["splits"] and sha256(p) == meta["splits"][split]["sha256"]:
            print(f"{split}: cached, skipping")
            continue
        arrs, fps = extract(a.faces, idx, bb, dev, a.size, a.bs, a.workers, a.tta, a.freq_extras)
        np.savez(p, **arrs)
        meta["splits"][split] = {"videos": int(len(arrs["y"])), "fake": int(arrs["y"].sum()),
                                 "frames_per_video": int(arrs["rgb"].shape[1]), "sha256": sha256(p),
                                 "bytes": p.stat().st_size, "frames_per_sec": round(fps, 1),
                                 "device": str(dev), "index_csv": str(idx)}
        meta_p.write_text(json.dumps(meta, indent=1))
        print(f"{split}: rgb{arrs['rgb'].shape} freq{arrs['freq'].shape} fake={int(arrs['y'].sum())}/{len(arrs['y'])} "
              f"@ {fps:.1f} frames/s on {dev}")
