"""Manifest-driven, group-disjoint development and sealed tests."""

import csv, hashlib, random
from collections import defaultdict, Counter
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps

LABELS = ["camera", "generated", "edited"]
PARTS = ["train", "fusion", "calibration", "test"]


def rgb(path):
    with Image.open(path) as im:
        if (
            im.width * im.height > 16000000
            or min(im.size) < 16
            or getattr(im, "n_frames", 1) != 1
        ):
            raise ValueError("Unsupported dimensions or animation")
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def discover(root):
    root = Path(root).resolve()
    manifests = sorted(root.rglob("veritas_manifest.csv"))
    if manifests:
        for f in manifests:
            with f.open(encoding="utf-8-sig") as fh:
                for r in csv.DictReader(fh):
                    r["path"] = r.get("path") or r.get("file_path")
                    r["identity"] = r.get("identity") or r.get("identity_id")
                    label = r.get("label") or r.get("class_label")
                    r["label"] = {
                        "real": "camera",
                        "ai_generated": "generated",
                        "ai_edited": "edited",
                    }.get(label, label)
                    if not r["path"] or str(r.get("consent_status", "")).lower() in {
                        "denied",
                        "withdrawn",
                        "rejected",
                    }:
                        raise ValueError("Missing path or permission denied")
                    p = (f.parent / r["path"]).resolve()
                    if (
                        not p.is_relative_to(root)
                        or not r.get("dataset")
                        or r.get("label") not in LABELS
                    ):
                        raise ValueError("Check manifest path, dataset and label")
                    yield dict(r, path=str(p))
    else:
        for p in sorted(root.rglob("*")):
            if p.suffix.lower() in {
                ".jpg",
                ".jpeg",
                ".png",
                ".webp",
            } and p.resolve().is_relative_to(root):
                family_map = {
                    "real": "camera",
                    "ai_generated": "generated",
                    "ai_edited": "edited",
                }
                # Never read masks, manifests or metadata as photos.
                dirs = p.relative_to(root).parts[:-1]
                if set(dirs) & {"masks", "metadata", "manifests"}:
                    continue
                if p.parent.name in LABELS:
                    yield dict(
                        path=str(p), label=p.parent.name, dataset=p.parent.parent.name
                    )
                elif any(n in family_map for n in dirs):
                    idx = next(i for i, n in enumerate(dirs) if n in family_map)
                    label = family_map[dirs[idx]]
                    family = dirs[idx + 1] if len(dirs) > idx + 1 else ""
                    yield dict(
                        path=str(p),
                        label=label,
                        dataset=dirs[idx - 1] if idx else root.name,
                        generator=family if label == "generated" else "",
                        manipulation_type=family if label == "edited" else "",
                    )
                elif p.parent.name in {"nature", "ai"} and p.parent.parent.name in {
                    "train",
                    "val",
                }:
                    family = p.parents[2].name
                    generated = p.parent.name == "ai"
                    yield dict(
                        path=str(p),
                        label="generated" if generated else "camera",
                        dataset=family,
                        generator=family if generated else "camera-reference",
                        holdout="1" if p.parent.parent.name == "val" else "0",
                    )


def prepare(rows, seed=42, cap=None, holdout=()):
    rows = list(rows)
    labels = {r["label"] for r in rows}
    if labels not in (set(LABELS[:2]), set(LABELS)):
        raise ValueError(
            "Attach camera/ and generated/ folders or veritas_manifest.csv. edited/ is optional."
        )
    known = {r["dataset"] for r in rows} | {r.get("generator") for r in rows}
    if any(not name or name not in known for name in holdout):
        raise ValueError("Unknown holdout. Check exact generator and dataset names.")
    rng = random.Random(seed)
    rng.shuffle(rows)
    taken = Counter()
    parent = {}

    def find(k):
        parent.setdefault(k, k)
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    seen = {}
    buckets = defaultdict(list)
    valid = []
    for r in rows:
        split = r.get("split") or ""
        if split not in (
            "",
            "train",
            "test",
            "external",
            "val",
            "validation",
            "calibration",
            "fusion",
        ):
            raise ValueError("Unknown explicit split")
        forced = bool(
            split in {"test", "val", "external", "validation", "calibration", "fusion"}
            or str(r.get("holdout", "")).lower() in {"1", "yes", "true"}
            or r["dataset"] in holdout
            or r.get("generator") in holdout
        )
        key = (r["label"], forced)
        if cap and taken[key] >= cap:
            continue
        p = Path(r["path"])
        x = rgb(p)
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if r.get("image_hash") and h != r["image_hash"].lower():
            raise ValueError("Image hash mismatch")
        if h in seen and seen[h]["label"] != r["label"]:
            raise ValueError("Conflicting duplicate labels")
        links = [k + ":" + r[k] for k in ("identity", "pair", "source_id") if r.get(k)]
        links.extend(
            "photo:" + r[k] for k in ("image_id", "original_image_id") if r.get(k)
        )
        for link in links:
            parent[find(link)] = find(h)
        if h in seen:
            seen[h]["forced"] |= forced
            continue
        small = cv2.resize(
            cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA
        )
        d = cv2.dct(small.astype("float32"))[:8, :8].flatten()[1:]
        ph = int.from_bytes(np.packbits(d > np.median(d)).tobytes(), "big")
        # Five disjoint bands ensure at least one exact band for Hamming distance <= 4.
        for i in range(5):
            b = (i, (ph >> (13 * i)) & 8191)
            for other, j in buckets[b]:
                if (ph ^ other).bit_count() <= 4:
                    parent[find(h)] = find(j)
            buckets[b].append((ph, h))
        r.update(
            sha=h,
            phash=hex(ph),
            forced=forced,
            width=x.shape[1],
            height=x.shape[0],
            codec=p.suffix.lower(),
        )
        seen[h] = r
        valid.append(r)
        taken[key] += 1
    groups = defaultdict(list)
    for r in valid:
        groups[find(r["sha"])].append(r)
    counts = Counter()
    for g, items in sorted(groups.items(), key=lambda kv: -len(kv[1])):

        def cost(part):
            return sum(
                (counts[part, r["label"]] + 1) / w
                for r in items
                for w in [dict(train=6, fusion=1, calibration=1, test=2)[part]]
            )

        part = "external" if any(r["forced"] for r in items) else min(PARTS, key=cost)
        for r in items:
            r.update(group=g, split=part)
            counts[part, r["label"]] += 1
    for part in PARTS:
        if any(counts[part, label] < 2 for label in labels):
            raise ValueError(
                f"Insufficient independent groups in {part}. Add more data."
            )
    for name in holdout:
        field = (
            "generator" if any(r.get("generator") == name for r in rows) else "dataset"
        )
        matches = [r for r in valid if r.get(field) == name]
        if not matches or any(r["split"] != "external" for r in matches):
            raise ValueError("Missing or leaking holdout. Check the sample cap.")
    return valid
