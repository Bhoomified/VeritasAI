"""SYNTHETIC test fixtures – for engineering verification ONLY.

Nothing produced here is a deepfake dataset. Results obtained on these fixtures verify that
code paths execute (shapes, I/O, training loop, calibration, checkpoint round-trip); they
are never reported as detection accuracy. Every artefact is tagged `synthetic_fixture=True`.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch


def make_video(path, frames=24, size=(160, 120), fps=12, seed=0, blank=False):
    """Write a small MP4 with moving rectangles (no faces)."""
    rng = np.random.default_rng(seed)
    w, h = size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError("OpenCV VideoWriter (mp4v) unavailable")
    for t in range(frames):
        img = np.zeros((h, w, 3), np.uint8) if blank else rng.integers(0, 40, (h, w, 3), dtype=np.uint8)
        if not blank:
            x = int((t * 5) % max(1, w - 40))
            cv2.rectangle(img, (x, 30), (x + 40, 80), (200, 180, 160), -1)
        vw.write(img)
    vw.release()
    return Path(path)


def make_feature_cache(out, n_train=96, n_val=48, n_test=48, T=8, D=32, F=64, signal=1.0, seed=0,
                       backbone="mobilenet_v3_small"):
    """Write a feature cache with the same layout as ml.features (rgb/freq/mask/y/uid/...).

    Fake videos get a mean shift of `signal` in appearance features and a small temporal
    flicker, so a working training loop must reach val AUC well above 0.5.
    A tiny randomly initialised backbone state dict is stored so checkpoints can be built;
    it is flagged and must never be deployed.
    """
    from .features import CACHE_VERSION, sha256
    from .nets import Backbone
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    bb = Backbone(backbone, pretrained=False)
    D = bb.dim if D is None else D
    meta = {"cache_version": CACHE_VERSION, "backbone": backbone, "imagenet_weights": False, "feature_dim": D,
            "freq_dim": F, "freq_extras": False, "synthetic_fixture": True, "preprocess": None, "splits": {}}
    for split, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        y = np.array([i % 2 for i in range(n)])
        rgb = rng.normal(0, 1, (n, T, D)).astype(np.float32)
        rgb[y == 1, :, : D // 4] += signal
        rgb[y == 1, 1::2] += 0.3 * signal                      # temporal flicker for the motion stream
        freq = rng.normal(0, 1, (n, T, F)).astype(np.float32)
        freq[y == 1, :, -8:] += 0.5 * signal
        mask = np.ones((n, T), bool)
        mask[rng.random((n, T)) < 0.05] = False
        p = out / f"{split}.npz"
        np.savez(p, rgb=rgb.astype(np.float16), freq=freq.astype(np.float16), mask=mask, y=y,
                 uid=np.array([f"{split}{i}" for i in range(n)]), group=np.array([f"g{split}{i}" for i in range(n)]),
                 method=np.array(["fixture"] * n))
        meta["splits"][split] = {"videos": n, "fake": int(y.sum()), "sha256": sha256(p), "frames_per_video": T}
    if D != bb.dim:
        # feature dim differs from the real backbone: store a projection-free placeholder state
        state = {k: v for k, v in bb.state_dict().items()}
    else:
        state = bb.state_dict()
    torch.save({"name": backbone, "state": state, "synthetic_fixture": True}, out / "backbone.pt")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return out
