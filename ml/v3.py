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

SCHEMA = "veritas-image-v3-b0-224-jpeg90-fft64-r1"
FILES = {"manifest.json", "encoder.pt", "heads.json", "metrics.json", "card.md"}
LOCK = threading.RLock()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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


def views(image):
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
    boxes = []
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        boxes = sorted(
            detector.detectMultiScale(a, 1.1, 5, minSize=(32, 32)), key=lambda b: -b[2]
        )[:4]
    crops = [small[y : y + d, x : x + c] for x, y, c, d in boxes]
    blur = float(cv2.Laplacian(a, cv2.CV_32F).var())
    info = dict(
        width=w,
        height=h,
        faces=len(crops),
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
            patch=np.r_[local.mean(0), local.std(0), local.max(0)],
        ),
        info,
    )


def encoder(pretrained=True):
    m = efficientnet_b0(weights="DEFAULT" if pretrained else None)
    m.classifier = torch.nn.Identity()
    return m.eval()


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
def features(model, images, batch=16, amp=False):
    items = [views(x) for x in images]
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
        name: logits(h, values[name]) if name in values else np.zeros(k)
        for name, h in heads.items()
    }


def stack(parts):
    return np.concatenate([np.r_[z, float(np.any(z))] for z in parts.values()])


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
    if len(labels) == 2 and top == 1:
        reasons.append("Binary training cannot separate generation from editing")
    return dict(
        category="inconclusive" if reasons else labels[top],
        reasons=reasons,
        votes=votes,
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
    heads = json.loads((root / "heads.json").read_text())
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


def active(folder, device="cpu"):
    with LOCK:
        root = Path(folder).resolve(strict=True)
        return cached(str(root), digest(root / "checksums.json"), device)
