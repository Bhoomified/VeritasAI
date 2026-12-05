"""Robustness evaluation of a trained checkpoint under controlled perturbations of the TEST face strips.

  python -m ml.robustness --checkpoint checkpoints/<run>.pt --faces faces/ffpp/<digest> \
      --index faces/ffpp/<digest>/ffpp_test.csv --out results/robustness_<run>.json

Perturbations are applied identically to real and fake videos, AFTER face cropping and BEFORE the
JPEG round trip used at inference: jpeg (re-compression quality), blur (Gaussian sigma), down
(downscale factor then upscale back to 224), bright (additive), drop (fraction of frames marked as
missing faces). The calibration, threshold and band stored in the checkpoint are reused unchanged.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from . import evaluation as E
from .faces import freq_features, jpeg_roundtrip, load_strip
from .inference import load_checkpoint

PERTURBATIONS = {
    "clean": [None],
    "jpeg": [70, 50, 30],
    "blur": [1.0, 2.0],
    "down": [2, 4],
    "bright": [-40, 40],
    "drop": [0.25, 0.5],
}


def perturb(faces, kind, level, rng):
    if kind == "clean":
        return faces, np.ones(len(faces), bool)
    out, mask = [], np.ones(len(faces), bool)
    for f in faces:
        if kind == "jpeg":
            f = cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, int(level)])[1], cv2.IMREAD_UNCHANGED)
        elif kind == "blur":
            f = cv2.GaussianBlur(f, (0, 0), float(level))
        elif kind == "down":
            s = f.shape[0]
            f = cv2.resize(cv2.resize(f, (s // int(level), s // int(level)), interpolation=cv2.INTER_AREA), (s, s))
        elif kind == "bright":
            f = np.clip(f.astype(int) + int(level), 0, 255).astype(np.uint8)
        out.append(f)
    if kind == "drop":
        mask[rng.random(len(faces)) < float(level)] = False
        mask[0] = True
    return np.stack(out) if out else faces, mask


@torch.no_grad()
def run(checkpoint, faces_dir, index_csv, seed=0):
    model, ck, dev = load_checkpoint(checkpoint, torch.device("cpu"))
    rows = list(csv.DictReader(open(index_csv)))
    calib = ck.get("calibration") or {"method": "temperature", "temperature": ck.get("temperature", 1.0)}
    thr = ck.get("threshold", 0.5)
    res = {}
    for kind, levels in PERTURBATIONS.items():
        for level in levels:
            rng = np.random.default_rng(seed)
            ys, zs = [], []
            for r in rows:
                faces = load_strip(Path(faces_dir) / f"{r['uid']}.jpg")
                faces, mask = perturb(faces, kind, level, rng)
                faces = np.ascontiguousarray(jpeg_roundtrip(faces))
                x = torch.from_numpy(faces).permute(0, 3, 1, 2).unsqueeze(0).float().div_(255)
                f = torch.from_numpy(freq_features(faces, extras=bool(ck.get("freq_extras")))).unsqueeze(0)
                zs.append(float(model(x, f, torch.from_numpy(mask).unsqueeze(0)).reshape(-1)[0]))
                ys.append(int(r["label"]))
            p = E.apply_calibration(zs, calib)
            res[f"{kind}:{level}"] = E.classification_report(ys, p, thr)
            print(kind, level, "AUC", round(res[f"{kind}:{level}"]["roc_auc"], 4))
    return {"checkpoint": ck.get("model_version"), "index": str(index_csv), "results": res}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--faces", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = run(a.checkpoint, a.faces, a.index)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
