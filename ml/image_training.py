"""Image experiments. Input CSV columns: path, label (0/1), group, split."""
import copy
import hashlib
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, roc_auc_score
from torch import nn

from . import evaluation as E
from .faces import FaceCropper, sha256_file
from .image import face_tensor
from .nets import Backbone


def manifest(csv, external=False):
    csv = Path(csv)
    rows = pd.read_csv(csv, dtype={"group": str})
    required = {"test"} if external else {"train", "val", "test"}
    if (set(rows.split) != required or rows[["group", "label", "path"]].isna().any().any()
            or rows.groupby("group").split.nunique().max() != 1
            or any(set(s.label) != {0, 1} for _, s in rows.groupby("split"))):
        raise ValueError("Require disjoint source groups and both binary classes in each split")
    rows["path"] = [str((csv.parent / p).resolve()) for p in rows.path]
    rows["digest"] = [sha256_file(p) for p in rows.path]
    if rows.digest.duplicated().any():
        raise ValueError("Duplicate file")
    return rows


def fingerprint(rows):
    return hashlib.sha256(rows[["digest", "group", "split", "label"]].to_csv(index=False).encode()).hexdigest()


@torch.no_grad()
def features(rows, bb, cropper, device):
    bb.eval()
    vectors, labels = [], []
    for i, row in enumerate(rows.itertuples()):
        if i % 100 == 0:
            print("Extracting", i, "/", len(rows))
        x = face_tensor(row.path, cropper)
        if x is not None:
            vectors.append(bb(x[None].to(device)).cpu())
            labels.append(row.label)
    print("Usable faces", len(labels), "/", len(rows))
    if set(labels) != {0, 1}:
        raise ValueError("Need usable faces of both classes")
    return torch.cat(vectors), torch.tensor(labels, dtype=torch.float32)


def evaluate(y, logits, cal, output):
    p = E.apply_calibration(logits, cal)
    t = cal["threshold"]
    result = E.classification_report(y, p, t)
    result["selective"] = E.AbstentionPolicy(t, cal["band"]).evaluate(y, p)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ConfusionMatrixDisplay.from_predictions(y, p >= t, ax=ax[0])
    RocCurveDisplay.from_predictions(y, p, ax=ax[1])
    PrecisionRecallDisplay.from_predictions(y, p, ax=ax[2])
    fig.tight_layout()
    fig.savefig(output)
    plt.show()
    return result


def train(rows, out, device, epochs=30, seed=42):
    torch.manual_seed(seed)
    start = time.perf_counter()
    bb = Backbone("efficientnet_b0").to(device)
    cropper = FaceCropper()

    def split(name):
        return features(rows[rows.split == name], bb, cropper, device)

    x, y = split("train")
    v, vy = split("val")
    head = nn.Linear(bb.dim, 1)
    opt = torch.optim.AdamW(head.parameters(), lr=0.003)
    loss = nn.BCEWithLogitsLoss(pos_weight=(1-y).sum()/y.sum())
    best, stalled = -1, 0
    for epoch in range(epochs):
        for idx in torch.randperm(len(y)).split(64):
            opt.zero_grad()
            loss(head(x[idx]).flatten(), y[idx]).backward()
            opt.step()
        auc = roc_auc_score(vy, head(v).detach().flatten())
        print(epoch + 1, "validation AUC", auc)
        if auc > best:
            best, stalled, weights = auc, 0, copy.deepcopy(head.state_dict())
        else:
            stalled += 1
            if stalled >= 4:
                break
    head.load_state_dict(weights)
    z = head(v).detach().flatten().numpy()
    a, b = E.fit_platt(z, vy.numpy())
    cal = dict(method="platt", split="val", a=a, b=b)
    pv = E.apply_calibration(z, cal)
    cal["threshold"] = E.youden_threshold(vy, pv)
    cal["band"] = E.fit_abstention_band(vy, pv, cal["threshold"])
    tx, ty = split("test")
    metrics = {"val": evaluate(vy.numpy(), z, cal, out/"validation.png"),
               "test": evaluate(ty.numpy(), head(tx).detach().flatten().numpy(), cal, out/"test.png")}
    model = nn.Sequential(bb.cpu(), head)
    digest = fingerprint(rows)
    ck = dict(format="veritas-image-v1", model_version=f"image-b0-{digest[:12]}-{seed}",
              model_state=model.state_dict(), split_digest=digest, detector=cropper.kind,
              seed=seed, epochs=epoch+1, synthetic_fixture=False, metrics=metrics, calibration=cal,
              parameters=sum(p.numel() for p in model.parameters()), seconds=time.perf_counter()-start)
    torch.save(ck, out/"image.pt")
    np.savez(out/"validation.npz", labels=vy.numpy(), logits=z)
    return metrics
