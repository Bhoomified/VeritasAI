"""Shared offline features, calibrated decision policy and restricted bundle reader."""

import hashlib
import json
import threading
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.special import softmax
from torchvision.models import efficientnet_b0

from .v3_data import LABELS

SCHEMA = "veritas-image-v3-b0-224-jpeg90-fft64-r2"
FILES = {"manifest.json", "encoder.pt", "heads.json", "metrics.json", "card.md"}
LOCK = threading.RLock()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def signal(tile):
    a = cv2.resize(tile, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    r = a - cv2.GaussianBlur(a, (5, 5), 1)
    lap = cv2.Laplacian(a, cv2.CV_32F)
    noise = [
        r.std(),
        np.abs(r).mean(),
        np.percentile(abs(r), 95),
        lap.var(),
        (r[:, 1:] * r[:, :-1]).mean(),
    ]
    z = (r - r.mean()) / (r.std() + 1e-6)
    local = r.reshape(8, 8, 8, 8).std(axis=(1, 3))
    hist = np.histogram(np.clip(r, -32, 32), bins=32, range=(-32, 32))[0] / r.size
    noise.extend(
        [
            local.mean(),
            local.std(),
            np.mean(z**3),
            np.mean(z**4) - 3,
            -np.sum(hist * np.log(hist + 1e-12)),
            (r[1:] * r[:-1]).mean(),
        ]
    )
    f = np.log1p(
        abs(
            np.fft.fftshift(
                np.fft.fft2((a - a.mean()) * np.outer(np.hanning(64), np.hanning(64)))
            )
        )
    )
    y, x = np.indices(f.shape) - 32
    radius = np.hypot(x, y).astype(int)
    radial = np.bincount(radius.ravel(), weights=f.ravel()) / np.bincount(
        radius.ravel()
    )
    p = f / (f.sum() + 1e-9)
    bands = [
        p[radius < 8].sum(),
        p[(radius >= 8) & (radius < 20)].sum(),
        p[radius >= 20].sum(),
    ]
    dct = abs(cv2.dct(a - a.mean()))
    freq = [
        *bands,
        bands[2] / (bands[0] + 1e-6),
        -(p * np.log(p + 1e-12)).sum(),
        np.polyfit(np.log(np.arange(1, 32)), radial[1:32], 1)[0],
        f.max(),
        p[abs(x) > abs(y)].sum(),
        dct.mean(),
        dct.std(),
        *radial[::4],
    ]
    return np.asarray(freq), np.asarray(noise), f, r


def patches(width, height, sizes=(128, 224, 256), stride=0.65, limit=15):
    """Spread a bounded grid over original pixels, including the far edge."""
    if limit < 1 or not 0 < stride <= 1 or not sizes or min(sizes) < 1:
        raise ValueError("Invalid patch configuration")
    levels = sorted({min(width, height, n) for n in sizes})
    grids = []
    for n in levels:

        def starts(dim):
            count = min(limit, 1 + int(np.ceil((dim - n) / max(1, n * stride))))
            return np.linspace(0, dim - n, count, dtype=int)

        grid = [(int(x), int(y), n, n) for y in starts(height) for x in starts(width)]
        grids.append(
            [
                grid[i]
                for i in np.linspace(0, len(grid) - 1, min(limit, len(grid)), dtype=int)
            ]
        )
    return [grid[i] for i in range(limit) for grid in grids if i < len(grid)][:limit]


def views(image, face_margin=1.25):
    h, w = image.shape[:2]
    # All classes get the same resampling and compression.
    small = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
    small = cv2.cvtColor(
        cv2.imdecode(
            cv2.imencode(
                ".jpg",
                cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 90],
            )[1],
            1,
        ),
        cv2.COLOR_BGR2RGB,
    )
    a = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    freq, noise, _, _ = signal(a)
    tiles = [
        signal(t)
        for n in (2, 3)
        for row in np.split(a[: (224 // n) * n, : (224 // n) * n], n)
        for t in np.split(row, n, axis=1)
    ]
    local = np.stack([np.r_[f, r] for f, r, _, _ in tiles])
    # Native-resolution windows supplement the codec-matched common grid.
    windows = patches(w, h)
    original = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    native = [signal(original[y : y + d, x : x + c]) for x, y, c, d in windows]
    native_features = np.stack([np.r_[f, r] for f, r, _, _ in native])
    color = small.astype(np.float32)
    color -= cv2.GaussianBlur(color, (5, 5), 1)
    color /= color.std(axis=(0, 1)) + 1e-6
    noise = np.r_[noise, (color * np.roll(color, 1, axis=2)).mean(axis=(0, 1))]
    boxes = []
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        boxes = sorted(
            detector.detectMultiScale(a, 1.1, 5, minSize=(32, 32)), key=lambda b: -b[2]
        )[:4]
    crops, coords = [], []
    for x, y, c, d in boxes:
        pad = max(0, (face_margin - 1) / 2)
        left, top = max(0, int((x - pad * c) * w / 224)), max(
            0, int((y - pad * d) * h / 224)
        )
        right, bottom = min(w, int(np.ceil((x + (1 + pad) * c) * w / 224))), min(
            h, int(np.ceil((y + (1 + pad) * d) * h / 224))
        )
        coords.append([left, top, right - left, bottom - top])
        crops.append(image[top:bottom, left:right])
    blur = float(cv2.Laplacian(a, cv2.CV_32F).var())
    info = dict(
        width=w,
        height=h,
        faces=len(crops),
        face_boxes=coords,
        exposure_clipped=round(float(((original <= 3) | (original >= 252)).mean()), 4),
        patch_boxes=windows,
        patch_strength=[round(float(v), 3) for v in native_features[:, len(freq)]],
        face_available=hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"),
        blur=round(blur, 2),
        residual_sd=round(float(noise[0]), 3),
        high_frequency=round(float(freq[2]), 4),
        patch_residual=[round(float(v), 2) for v in local[4:, len(freq)]],
        poor=min(w, h) < 96 or blur < 12,
    )
    return (
        [small, *crops],
        dict(
            frequency=freq,
            noise=noise,
            patch=np.r_[
                local.mean(0),
                local.std(0),
                local.max(0),
                native_features.mean(0),
                np.sort(native_features, axis=0)[-3:].mean(0),
            ],
        ),
        info,
    )


def encoder(pretrained=True):
    m = efficientnet_b0(weights="DEFAULT" if pretrained else None)
    m.classifier = torch.nn.Identity()
    return m.eval()


def clip_visual(pretrained):
    import open_clip

    import os

    source = os.getenv("VERITAS_CLIP_WEIGHTS")
    if pretrained and source:
        from open_clip.openai import load_openai_model

        if (
            digest(source)
            != "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
        ):
            raise ValueError("Unexpected OpenAI ViT-B-32.pt checksum")
        return (
            load_openai_model(source, device="cpu").visual.eval().requires_grad_(False)
        )
    model = open_clip.create_model(
        "ViT-B-32-quickgelu", pretrained="openai" if pretrained else None
    )
    return model.visual.eval().requires_grad_(False)


def clip_features(visual, frames, device):
    x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).to(device).float() / 255
    mean = x.new_tensor([0.48145466, 0.4578275, 0.40821073])
    std = x.new_tensor([0.26862954, 0.26130258, 0.27577711])
    vectors = visual((x - mean[:, None, None]) / std[:, None, None])
    return torch.nn.functional.normalize(vectors.float(), dim=1).cpu().numpy()


def tensors(crops, device):
    x = (
        torch.from_numpy(np.stack([cv2.resize(a, (224, 224)) for a in crops]))
        .permute(0, 3, 1, 2)
        .to(device)
        .float()
        / 255
    )
    return (
        x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]


@torch.inference_mode()
def features(model, images, batch=16, amp=False, face_head=None, face_margin=1.25):
    items = [views(x, face_margin) for x in images]
    crops = [v for group, _, _ in items for v in group]
    dev = next(model.parameters()).device
    chunks = []
    i = 0
    while i < len(crops):
        try:
            with torch.autocast("cuda", enabled=amp and dev.type == "cuda"):
                chunks.append(
                    model(tensors(crops[i : i + batch], dev)).float().cpu().numpy()
                )
            i += batch
        except torch.cuda.OutOfMemoryError:
            if batch == 1:
                raise
            torch.cuda.empty_cache()
            batch = max(1, batch // 2)
    vectors = iter(np.concatenate(chunks))
    for group, values, info in items:
        values["whole"] = next(vectors)
        faces = [next(vectors) for _ in group[1:]]
        if faces:
            values["face"] = np.mean(faces, axis=0)
            if face_head:
                info["face_logits"] = logits(face_head, faces).tolist()
    if hasattr(model, "clip_visual"):
        for start in range(0, len(items), batch):
            block = items[start : start + batch]
            frames = [group[0] for group, _, _ in block]
            embeddings = clip_features(model.clip_visual, frames, dev)
            for (_, values, _), embedding in zip(block, embeddings):
                values["clip"] = embedding
    return [(values, info) for _, values, info in items]


def logits(head, x):
    a = (np.asarray(x) - head["mean"]) / head["scale"]
    z = a @ np.asarray(head["weights"]).T + head["bias"]
    if z.shape[-1] == 1:
        z = np.concatenate([np.zeros_like(z), z], axis=-1)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite logits")
    return z


def component(heads, values, k):
    return {
        name: logits(h, values[name]) if name in values else None
        for name, h in heads.items()
    }


def stack(parts):
    # A missing modality has a zero feature vector and explicit presence bit.
    # It never participates as a prediction in a vote or probability average.
    k = len(next(z for z in parts.values() if z is not None))
    return np.concatenate(
        [np.r_[z, 1.0] if z is not None else np.zeros(k + 1) for z in parts.values()]
    )


def decide(spec, heads, values, info):
    labels = spec["labels"]
    parts = component(heads["branches"], values, len(labels))
    scores = softmax(logits(heads["fusion"], stack(parts)) / spec["temperature"])
    top = int(scores.argmax())
    votes = {n: labels[int(z.argmax())] for n, z in parts.items() if n in values}
    reasons = []
    if "face" in heads["branches"] and not info.get("face_available"):
        reasons.append("Face component unavailable in this OpenCV build")
    if info["poor"]:
        reasons.append("Low resolution or weak detail")
    if scores[top] < spec["minimum"] or spec["minimum"] == 1:
        reasons.append("Below validation cutoff")
    if (
        len(set(votes.values())) > 1
        and list(votes.values()).count(labels[top]) <= len(votes) / 2
    ):
        reasons.append("Branches disagree")
    # A binary positive supports AI involvement without resolving the subtype.
    # Abstain when both learned full-frame heads contradict a camera verdict.
    if top == 0 and all(votes.get(name) in ("generated", "edited") for name in ("whole", "clip")):
        reasons.append("Both full-image detectors suspect AI involvement")
    return dict(
        category="inconclusive" if reasons else labels[top],
        reasons=reasons,
        votes=votes,
        entropy=float(-np.sum(scores * np.log(scores + 1e-12))),
        branch_logits={
            n: z.tolist() if z is not None else None for n, z in parts.items()
        },
        scores=dict(zip(labels, scores.tolist())),
        **info,
    )


def load_bundle(folder, device="cpu", testing=False):
    root = Path(folder)
    sums = json.loads((root / "checksums.json").read_text())
    if set(sums) != FILES or any(digest(root / n) != sums[n] for n in FILES):
        raise ValueError("Checksum mismatch")
    spec = json.loads((root / "manifest.json").read_text())
    if (
        spec["schema"] != SCHEMA
        or spec["labels"] not in (LABELS, LABELS[:2])
        or not 0 < spec["temperature"] < 100
        or not 0.5 <= spec["minimum"] <= 1
    ):
        raise ValueError("Incompatible manifest")
    if not testing and (
        spec["mode"] not in ("balanced", "full") or spec["eligible"] is not True
    ):
        raise ValueError("Research only")
    config = spec["configuration"]
    if (
        hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        != spec["configuration_sha256"]
        or config["split"] != spec["split_sha256"]
        or spec["mode"] != config["mode"]
        or spec["input_rgb"] != [224, 224, 3]
        or not 1 <= config["face_margin"] <= 2
    ):
        raise ValueError("Configuration mismatch")
    heads = json.loads((root / "heads.json").read_text())
    if list(heads["branches"]) != spec["feature_order"]:
        raise ValueError("Feature order mismatch")
    report = json.loads((root / "metrics.json").read_text())["fusion"]
    if (
        report["n"] < 1
        or not 0 <= report["accuracy"] <= 1
        or not spec["datasets"]
        or len(spec["split_sha256"]) != 64
    ):
        raise ValueError("Missing evaluation evidence")
    if not testing and spec["minimum"] >= 1:
        raise ValueError("No selected operating point")
    net = encoder(False)
    if config.get("clip"):
        net.clip_visual = clip_visual(False)
    net.load_state_dict(
        torch.load(root / "encoder.pt", map_location="cpu", weights_only=True)
    )
    net.to(device)
    values, info = features(net, [np.zeros((224, 224, 3), np.uint8)])[0]
    values["face"] = values["whole"]
    k = len(spec["labels"])
    if not (set(values) - {"face"} <= set(heads["branches"]) <= set(values)):
        raise ValueError("Unexpected branches")
    for name, h in heads["branches"].items():
        if logits(h, values[name]).shape != (k,):
            raise ValueError("Feature schema mismatch")
    if len(decide(spec, heads, values, info)["scores"]) != k or len(
        heads["fusion"]["bias"]
    ) != (1 if k == 2 else k):
        raise ValueError("Fusion shape")
    return spec, heads, net


@lru_cache(maxsize=1)
def cached(path, checksum, device):
    return load_bundle(path, device)


def resolve_device(device):
    if device not in {"auto", "cuda", "mps", "cpu"}:
        raise ValueError("Unknown device")
    if device in {"auto", "cuda"} and torch.cuda.is_available():
        return "cuda"
    if device in {"auto", "mps"} and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def active(folder, device="cpu"):
    with LOCK:
        root = Path(folder).resolve(strict=True)
        key = digest(root / "checksums.json")
        selected = resolve_device(device)
        try:
            return cached(str(root), key, selected)
        except (RuntimeError, NotImplementedError):
            if selected == "cpu":
                raise
            return cached(str(root), key, "cpu")
