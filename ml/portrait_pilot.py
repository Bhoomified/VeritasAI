"""Research-only FFHQ vs StyleGAN2 portrait pilot. No user media required."""
import argparse
import copy
import hashlib
import io
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn

from . import evaluation as E
from .faces import FaceCropper, PreprocessConfig
from .nets import Backbone

SOURCE = "https://github.com/bhunakit/HeadshotClassification.git"
REV = "d9c8a26912a5a1f866855801ac319f365855b8ee"
SEED = 42


def dataset(root):
    """Only read pinned image blobs. Never load upstream models or code."""
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True)

    if not root.exists():
        root.mkdir(parents=True)
        git("init", "-q")
        git("fetch", "--depth=1", SOURCE, REV)
        git("checkout", REV, "--", "data", "data_crossval")
    for line in git("ls-tree", "-r", REV, "--", "data", "data_crossval").splitlines():
        info, name = line.split("\t")
        if name.endswith((".jpg", ".png")):
            raw = (root / name).read_bytes()
            blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
            if info.split() != ["100644", "blob", blob]:
                raise ValueError(f"Changed source image {name}")
            yield name, raw


def normalize(raw):
    # Original FFHQ is PNG, generated JPEG Q75. Give lossless inputs the
    # same JPEG quantization/subsampling before a common upload-style Q95 pass.
    img = Image.open(io.BytesIO(raw))
    if img.size != (128, 128) or img.format not in ("JPEG", "PNG"):
        raise ValueError("Unexpected input format")
    if img.format == "PNG":
        buf = io.BytesIO()
        img.convert("RGB").save(buf, "JPEG", quality=75, subsampling=2)
        img = Image.open(buf)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=95)
    return cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)


def phash(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dct = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8]
    return int.from_bytes(np.packbits(dct > np.median(dct)).tobytes(), "big")


@torch.no_grad()
def extract(root, bb, dev):
    cropper = FaceCropper(config=PreprocessConfig(detector="haar"))
    early = bb.net.features[:-2].eval()
    chunks, batch, labels, names, hashes = [], [], [], [], []
    excluded = {"near_duplicate": 0, "no_face": 0}
    seen = 0

    def flush():
        x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).to(dev).float()/255
        chunks.append(early((x-bb.mean)/bb.std).cpu())
        batch.clear()

    for name, raw in dataset(root):
        seen += 1
        frame = normalize(raw)
        h = phash(frame)
        if any((h ^ prev).bit_count() <= 5 for prev in hashes):
            excluded["near_duplicate"] += 1
            continue
        boxes = [b for b in cropper.detect(frame) if min(b[2:]) >= 32]
        if not boxes:
            excluded["no_face"] += 1
            continue
        hashes.append(h)
        labels.append(int(name.split("/")[1] == "fake"))
        names.append(name)
        batch.append(cropper.crop(frame, max(boxes, key=lambda b: b[2]*b[3])))
        if len(batch) == 32:
            flush()
            if len(names) % 320 == 0:
                print(f"Extracted {len(names)}/6000", flush=True)
    if batch:
        flush()
    if seen != 6000:
        raise ValueError("Incomplete dataset")
    return torch.cat(chunks), torch.tensor(labels), names, excluded


def backbone(dev):
    if os.getenv("VERITAS_OFFLINE"):
        raise RuntimeError("ImageNet weights required. Unset VERITAS_OFFLINE.")
    return Backbone("efficientnet_b0").eval().to(dev)


def partitions(names, y):
    """Keep the original crossval folder sealed. Split development images by class."""
    rng = random.Random(SEED)
    splits = {s: [] for s in ("train", "val", "calibration", "test")}
    splits["test"] = [i for i, n in enumerate(names) if n.startswith("data_crossval/")]
    for label in (0, 1):
        pool = [i for i, n in enumerate(names) if n.startswith("data/") and y[i] == label]
        rng.shuffle(pool)
        k = len(pool)//8
        splits["val"].extend(pool[:k])
        splits["calibration"].extend(pool[k:2*k])
        splits["train"].extend(pool[2*k:])
    if sorted(sum(splits.values(), [])) != list(range(len(names))):
        raise ValueError("Split overlap or missing sample")
    for ids in splits.values():
        if len(torch.unique(y[ids])) != 2:
            raise ValueError("Need both classes in every partition")
    return {s: torch.tensor(ids) for s, ids in splits.items()}


def train(data, bb, dev, out):
    x, y, names, excluded = data
    ids = partitions(names, y)
    counts = {s: dict(real=int((y[i] == 0).sum()), generated=int(y[i].sum())) for s, i in ids.items()}
    print("Usable faces", counts, "Excluded", excluded, flush=True)
    mapping = {s: [names[i] for i in idx.tolist()] for s, idx in ids.items()}
    digest = hashlib.sha256(json.dumps(mapping, sort_keys=True).encode()).hexdigest()
    head = nn.Linear(bb.dim, 1).to(dev)
    model = nn.Sequential(bb, head)
    tail = nn.Sequential(bb.net.features[-2:], bb.net.avgpool, nn.Flatten(), head)
    x = x.to(dev).contiguous(memory_format=torch.channels_last)
    y = y.to(dev)
    ids = {s: t.to(dev) for s, t in ids.items()}
    loss_fn = nn.BCEWithLogitsLoss()
    history = []
    candidates = {}

    @torch.no_grad()
    def predict(split):
        tail.eval()
        idx = ids[split]
        scores = torch.cat([tail(x[i]).flatten() for i in idx.split(64)])
        return y[idx].cpu().numpy(), scores.cpu().numpy()

    def fit(stage, epochs, opt):
        best, stale = -1, 0
        for epoch in range(1, epochs+1):
            # Preserve ImageNet BN statistics on this small portrait collection.
            tail.eval()
            train_ids = ids["train"]
            total = 0
            for i in train_ids[torch.randperm(len(train_ids), device=dev)].split(64):
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(tail(x[i]).flatten(), y[i].float())
                loss.backward()
                opt.step()
                total += loss.detach() * len(i)
            labels, z = predict("val")
            auc = float(E.roc_auc_score(labels, z))
            history.append(dict(stage=stage, epoch=epoch, loss=float(total)/len(train_ids), val_auc=auc))
            print(history[-1], flush=True)
            if auc > best:
                best, stale = auc, 0
                candidates[stage] = (best, epoch, copy.deepcopy(tail.state_dict()))
            else:
                stale += 1
                if stale >= 2:
                    break
        tail.load_state_dict(candidates[stage][2])

    bb.freeze(0)
    fit("baseline", 6, torch.optim.AdamW(head.parameters(), lr=0.003))
    bb.freeze(2)
    fit("fine_tuned", 5, torch.optim.AdamW([
        {"params": tail[0].parameters(), "lr": 0.0001},
        {"params": head.parameters(), "lr": 0.001}]))
    winner = max(candidates, key=lambda key: candidates[key][0])
    result = dict(source=SOURCE, revision=REV, split_digest=digest, splits=counts,
                  excluded=excluded, seed=SEED, device=str(dev), torch=str(torch.__version__),
                  opencv=cv2.__version__, selected_by_validation=winner, history=history, models={})
    # Lock both operating points before opening the test partition.
    for stage, (auc, epoch, weights) in candidates.items():
        tail.load_state_dict(weights)
        labels, z = predict("calibration")
        a, b = E.fit_platt(z, labels)
        cal = dict(method="platt", split="val", subset="calibration", a=a, b=b)
        p = E.apply_calibration(z, cal)
        t = E.youden_threshold(labels, p)
        band = 1.0  # abstain on all if no candidate meets the empirical target
        for width in np.arange(50)/100:
            mask = np.abs(p-t) >= width
            if mask.sum() >= 50 and np.mean((p[mask] >= t) != labels[mask]) <= .10:
                band = float(width)
                break
        cal.update(threshold=t, band=band)
        result["models"][stage] = dict(epoch=epoch, val_auc=auc, calibration=cal,
                                       calibration_policy=E.AbstentionPolicy(t, band).evaluate(labels, p))

    for stage, (_, _, weights) in candidates.items():
        tail.load_state_dict(weights)
        m = result["models"][stage]
        cal = m["calibration"]
        labels, z = predict("test")
        p = E.apply_calibration(z, cal)
        t = cal["threshold"]
        test = E.classification_report(labels, p, t)
        test["policy"] = E.AbstentionPolicy(t, cal["band"]).evaluate(labels, p)
        m["test"] = test
        print(stage, "test:", test, flush=True)
        ck = dict(format="veritas-image-v1", model_version=f"portrait-pilot-{stage}-{digest[:10]}",
                  detector="haar", epochs=m["epoch"], synthetic_fixture=False, split_digest=digest,
                  calibration=cal, metrics={"val": {"roc_auc": m["val_auc"]}, "test": test},
                  model_state={k: v.cpu() for k, v in model.state_dict().items()})
        torch.save(ck, out/f"{stage}.pt")
        m["checkpoint_sha256"] = hashlib.sha256((out/f"{stage}.pt").read_bytes()).hexdigest()
    return result


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.monotonic()
    bb = backbone(dev)
    data = extract(args.data, bb, dev)
    result = train(data, bb, dev, out)
    result["seconds"] = round(time.monotonic()-start, 2)
    (out/"metrics.json").write_text(json.dumps(clean(result), indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
