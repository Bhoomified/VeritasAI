"""Evaluate a FROZEN trained head checkpoint on a cached feature split of another dataset (cross-dataset).

  python -m ml.eval_checkpoint --checkpoint checkpoints/<run>.pt --npz feats/celebdf_m1.0_efficientnet_b0/test.npz \
      --name celebdf --out results/cross

Nothing is fitted here: calibration, threshold and abstention band are the checkpoint's own
(validation-fitted) values. The feature cache must come from the checkpoint's backbone and the same
face-crop margin the checkpoint was trained with (checked against the cache's meta.json when present).
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from . import evaluation as E
from .features import load_split
from .inference import load_checkpoint


def evaluate(checkpoint, npz, name="cross"):
    model, ck, _ = load_checkpoint(checkpoint, torch.device("cpu"))
    if ck.get("kind") != "head":
        raise SystemExit("only frozen-feature head checkpoints (ml.train_head) can be evaluated on cached features")
    meta_p = Path(npz).parent / "meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    if meta and meta.get("backbone") != ck["backbone"]:
        raise SystemExit(f"feature cache backbone {meta.get('backbone')} != checkpoint backbone {ck['backbone']}")
    cpre = ck.get("preprocess") or {}
    cm = (cpre.get("preprocess") if isinstance(cpre, dict) and "preprocess" in cpre else cpre or {}).get("margin")
    mpre = meta.get("preprocess") or {}
    em = (mpre.get("preprocess") if "preprocess" in mpre else mpre).get("margin")
    if cm is not None and em is not None and abs(float(cm) - float(em)) > 1e-6:
        raise SystemExit(f"face-crop margin mismatch: checkpoint {cm} vs cache {em}")
    X, F, M, y = load_split(npz)
    with torch.inference_mode():
        z = model.head(X, F, M)[0].reshape(-1).numpy()
    p = E.apply_calibration(z, ck.get("calibration") or {})
    thr, band = float(ck["threshold"]), float(ck["abstain_band"])
    y = y.numpy().astype(int)
    rep = E.classification_report(y, p, thr)
    rep["roc_auc_ci95"] = E.bootstrap_ci(y, p, "roc_auc", seed=0)
    decided = np.abs(p - thr) >= band
    rep["coverage"] = float(decided.mean())
    rep["selective_risk"] = float(((p[decided] >= thr) != y[decided]).mean()) if decided.any() else None
    pre = meta.get("preprocess") or {}
    return {"experiment": "cross-dataset evaluation of a frozen checkpoint", "utc": datetime.now(timezone.utc).isoformat(),
            "checkpoint": Path(checkpoint).name, "trained_on": ck.get("feature_cache"), "eval_set": name, "npz": str(npz),
            "eval_preprocess": pre, "n": int(len(y)), "n_fake": int(y.sum()), "metrics": rep,
            "protocol": "checkpoint frozen; calibration/threshold/band from its own validation split; evaluated once"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--name", default="cross")
    ap.add_argument("--out", default="results/cross")
    a = ap.parse_args(argv)
    r = evaluate(a.checkpoint, a.npz, a.name)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    p = Path(a.out) / f"{a.name}_{Path(a.checkpoint).stem}.json"
    p.write_text(json.dumps(r, indent=1, default=float))
    m = r["metrics"]
    print(f"{a.name}: n={r['n']} AUC {m['roc_auc']:.4f} CI {m['roc_auc_ci95']} acc {m['accuracy']:.3f} "
          f"coverage {m['coverage']:.3f} sel.risk {m['selective_risk']}  saved {p}")
    return r


if __name__ == "__main__":
    main()
