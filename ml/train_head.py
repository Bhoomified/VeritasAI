"""Step 3 (approaches A-frozen, B, C) – train a small head on cached features.

  # Approach A (frozen CNN, frame classifier + aggregation)
  python -m ml.train_head --feats feats/ffpp_effb0 --head frame_prob
  # Approach B (frozen CNN + temporal model); original baseline = resnext50 feats + lstm
  python -m ml.train_head --feats feats/ffpp_effb0 --head gru --cross feats/celebdf_effb0/test.npz
  # Approach C (tri-stream fusion) and its ablations
  python -m ml.train_head --feats feats/ffpp_effb0 --head fusion --streams amf --fusion gated
  python -m ml.train_head --feats feats/ffpp_effb0 --head fusion --streams af --mod-drop 0 --aux-w 0

Protocol (identical for every head)
  * model selection and early stopping on VALIDATION ROC-AUC only;
  * with --seeds N the deployed checkpoint is the seed with the best VALIDATION AUC
    (Phase-1 code selected on test AUC – fixed, see docs/PHASE1_AUDIT.md F1);
  * threshold (Youden J), temperature (NLL) and abstention band are fitted on validation;
  * test / cross-dataset sets are evaluated once, after all choices are frozen.
Outputs: checkpoints/<run>.pt, results/runs/<run>/{config,history,metrics}.json,
         results/runs/<run>/pred_<split>.npz, one row appended to results/results.csv|jsonl.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import evaluation as E
from .evalutils import pick_device, seed_all, time_it
from .features import load_split
from .nets import Backbone, VideoModel, build_any_head, count_params

CKPT_FORMAT = "veritas-v3"


def augment(rgb, frq, mask, p_drop=0.15, noise=0.05):
    """Feature-space augmentation: random frame dropout (replaced by previous kept frame) + noise."""
    B, T = rgb.shape[:2]
    keep = torch.rand(B, T, device=rgb.device) > p_drop
    keep[:, 0] = True
    idx = torch.arange(T, device=rgb.device).expand(B, T) * keep
    idx = torch.cummax(idx, 1).values
    rgb = torch.gather(rgb, 1, idx.unsqueeze(-1).expand_as(rgb))
    frq = torch.gather(frq, 1, idx.unsqueeze(-1).expand_as(frq))
    mask = torch.gather(mask, 1, idx)
    return rgb + noise * torch.randn_like(rgb) * rgb.std(), frq, mask


@torch.no_grad()
def predict(model, rgb, frq, mask, dev, bs=256, with_extra=False):
    model.eval()
    logits, extras = [], []
    for i in range(0, len(rgb), bs):
        z, ex = model(rgb[i:i + bs].to(dev), frq[i:i + bs].to(dev), mask[i:i + bs].to(dev))
        logits.append(z.float().cpu())
        if with_extra:
            extras.append({k: v.float().cpu() for k, v in ex.items()})
    z = torch.cat(logits).numpy()
    if not with_extra:
        return z
    merged = {k: torch.cat([e[k] for e in extras]).numpy() for k in (extras[0] if extras else {})}
    return z, merged


def head_kwargs(a, freq_dim):
    return {"freq_dim": freq_dim, "hid": a.hid, "drop": a.drop, "streams": a.streams, "fusion": a.fusion,
            "motion": a.motion, "mod_drop": a.mod_drop}


def run_seed(a, seed, data, log):
    seed_all(seed)
    dev = pick_device(a.device)
    (Xtr, Ftr, Mtr, ytr), (Xva, Fva, Mva, yva) = data["train"], data["val"]
    model = build_any_head(a.head, Xtr.shape[-1], **head_kwargs(a, Ftr.shape[-1])).to(dev)
    pos_w = torch.tensor(float((len(ytr) - ytr.sum()) / max(float(ytr.sum()), 1.0)), device=dev) if a.class_weight else None
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * ((len(ytr) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=max(steps, 1))
    best, best_state, bad, hist = -1.0, None, 0, []
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(ytr))
        tot, nb = 0.0, 0
        for i in range(0, len(ytr), a.bs):
            b = perm[i:i + a.bs]
            x, f, m, y = Xtr[b].to(dev), Ftr[b].to(dev), Mtr[b].to(dev), ytr[b].to(dev)
            if a.augment:
                x, f, m = augment(x, f, m)
            logit, extra = model(x, f, m)
            loss = lossf(logit, y)
            if "aux" in extra and a.aux_w > 0:                   # every stream must be predictive alone
                loss = loss + a.aux_w * lossf(extra["aux"], y.unsqueeze(1).expand_as(extra["aux"]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot, nb = tot + float(loss.item()), nb + 1
        zva, exva = predict(model, Xva, Fva, Mva, dev, with_extra=True)
        pva = E.sigmoid(zva)
        auc = E.classification_report(yva.numpy(), pva)["roc_auc"]
        vloss = float(nn.functional.binary_cross_entropy_with_logits(torch.from_numpy(zva), yva).item())
        row = {"epoch": ep + 1, "train_loss": tot / max(nb, 1), "val_loss": vloss, "val_auc": auc}
        if "gates" in exva:
            row["val_gate_mean"] = exva["gates"].mean(0).round(4).tolist()
            row["val_gate_entropy"] = float(exva["gate_entropy"].mean())
        hist.append(row)
        log(f"seed {seed} epoch {ep + 1:02d} train_loss {row['train_loss']:.4f} val_loss {vloss:.4f} val_auc {auc:.4f}"
            + (f" gates {row['val_gate_mean']}" if "val_gate_mean" in row else ""))
        if getattr(a, "fixed_epochs", False):            # pre-registered epoch count: no validation-based stopping
            best = auc
            continue
        if auc == auc and auc > best + 1e-4:
            best, bad = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    if best_state is None:   # validation AUC undefined (single class) – keep last state, flag it
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best, hist


def evaluate_frozen(model, data, cross, dev, calib):
    """Apply frozen threshold/temperature/abstention to every evaluation split."""
    out, preds = {}, {}
    for name, d in [("val", data["val"])] + ([("test", data["test"])] if "test" in data else []) + cross:
        X, F, M, y = d
        z, ex = predict(model, X, F, M, dev, with_extra=True)
        p_raw = E.sigmoid(z)
        p_cal = E.apply_calibration(z, calib)
        rep = E.classification_report(y.numpy(), p_cal, calib["threshold"])
        rep["raw_ece"] = E.expected_calibration_error(y.numpy(), p_raw)
        rep["raw_brier"] = E.calibration_report(y.numpy(), p_raw)["brier"]
        rep.update(E.risk_coverage(y.numpy(), p_cal, calib["threshold"]))
        rep["abstention"] = E.AbstentionPolicy(calib["threshold"], calib["band"]).evaluate(y.numpy(), p_cal)
        rep["reliability"] = E.reliability_curve(y.numpy(), p_cal)
        if name != "val" and len(np.unique(y.numpy())) == 2:
            rep["roc_auc_ci95"] = E.bootstrap_ci(y.numpy(), p_cal, "roc_auc", n=500)
        if "gates" in ex:
            rep["gate_mean"] = ex["gates"].mean(0).tolist()
            rep["gate_entropy"] = float(ex["gate_entropy"].mean())
            rep["stream_auc"] = {s: E.classification_report(y.numpy(), E.sigmoid(ex["stream_logits"][:, i]))["roc_auc"]
                                 for i, s in enumerate(("appearance", "motion", "frequency"))}
        out[name] = rep
        preds[name] = {"y": y.numpy(), "logit": z, "p": p_cal}
    return out, preds


def calibrate(model, val, dev, target_risk, method="platt"):
    """Fit calibration, decision threshold and abstention band on VALIDATION data only."""
    X, F, M, y = val
    z = predict(model, X, F, M, dev)
    if method == "platt":
        a_, b_ = E.fit_platt(z, y.numpy())
        calib = {"method": "platt", "a": a_, "b": b_, "temperature": 1.0 / a_}
    elif method == "temperature":
        calib = {"method": "temperature", "temperature": E.fit_temperature(z, y.numpy())}
    else:
        calib = {"method": "none", "temperature": 1.0}
    p = E.apply_calibration(z, calib)
    calib["threshold"] = E.youden_threshold(y.numpy(), p)
    calib["band"] = E.fit_abstention_band(y.numpy(), p, calib["threshold"], target_risk)
    calib["target_selective_risk"] = target_risk
    calib["fitted_on"] = f"validation ({len(y)} videos)"
    return calib


def append_results(results_dir, row):
    """Append one run to results.jsonl/results.csv; an exclusive lock makes parallel workers safe."""
    import fcntl
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / ".results.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _append_locked(results_dir, row)


def _append_locked(results_dir, row):
    with open(results_dir / "results.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    flat = {k: v for k, v in row.items() if not isinstance(v, (dict, list))}
    p = results_dir / "results.csv"
    existing = list(csv.DictReader(open(p))) if p.exists() else []
    keys = list(dict.fromkeys([k for r in existing for k in r] + list(flat)))
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in existing + [flat]:
            w.writerow(r)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--head", default="gru", help="frame_prob|frame_logit|frame_max|mean|max|lstm|gru|tcn|attn|fusion")
    ap.add_argument("--cross", nargs="*", default=[], help="npz files from OTHER datasets (never used for selection)")
    ap.add_argument("--no-test", action="store_true", help="development run: do not touch test.npz")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--hid", type=int, default=128)
    ap.add_argument("--drop", type=float, default=0.3)
    ap.add_argument("--aux-w", type=float, default=0.3)
    ap.add_argument("--mod-drop", type=float, default=0.2)
    ap.add_argument("--fusion", default="gated", choices=["concat", "equal", "learned", "gated"])
    ap.add_argument("--motion", default="signed", choices=["signed", "abs", "both"])
    ap.add_argument("--streams", default="amf", help="fusion ablation: any of a(ppearance) m(otion) f(requency)")
    ap.add_argument("--frames", type=int, default=0, help="use only K uniformly spaced cached frames (0 = all)")
    ap.add_argument("--no-augment", dest="augment", action="store_false")
    ap.add_argument("--no-class-weight", dest="class_weight", action="store_false")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=42)
    ap.add_argument("--target-risk", type=float, default=0.1, help="selective risk the abstention band aims for")
    ap.add_argument("--calibration", default="platt", choices=["platt", "temperature", "none"])
    ap.add_argument("--cost", action="store_true", help="also measure full backbone+head CPU cost")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--results", default="results")
    ap.add_argument("--approach", default="", help="override approach label for results table")
    ap.add_argument("--fixed-epochs", action="store_true",
                    help="train exactly --epochs epochs and keep the final weights (no early stopping on validation)")
    ap.add_argument("--seed-select", default="val", choices=["val", "first"],
                    help="deployed seed: best validation AUC, or the first seed (pre-registered, no selection)")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)

    feats = Path(a.feats)
    meta = json.loads((feats / "meta.json").read_text()) if (feats / "meta.json").exists() else {}
    bb = torch.load(feats / "backbone.pt", map_location="cpu", weights_only=True)

    def sub(d):
        if not a.frames:
            return d
        T = d[0].shape[1]
        idx = torch.from_numpy(np.unique(np.linspace(0, T - 1, a.frames).round().astype(int)))
        return tuple(t[:, idx] if t.dim() > 1 else t for t in d)

    data = {"train": sub(load_split(feats / "train.npz")), "val": sub(load_split(feats / "val.npz"))}
    if not a.no_test and (feats / "test.npz").exists():
        data["test"] = sub(load_split(feats / "test.npz"))
    cross = [(f"cross{i}:{Path(p).parent.name}", sub(load_split(p))) for i, p in enumerate(a.cross)]
    dev = pick_device(a.device)

    approach = a.approach or ("A" if a.head.startswith("frame") else "C" if a.head == "fusion" else "B")
    head_desc = a.head if a.head != "fusion" else f"fusion-{a.streams}-{a.fusion}-md{a.mod_drop}-aux{a.aux_w}-{a.motion}"
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}_{bb['name']}_{head_desc}{a.tag}"
    run_dir = Path(a.results) / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logf = open(run_dir / "train.log", "w")

    def log(msg):
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    t_start = time.perf_counter()
    seeds = []
    for s in range(a.seeds):
        seed = a.seed0 + s
        model, val_auc, hist = run_seed(a, seed, data, log)
        calib = calibrate(model, data["val"], dev, a.target_risk, a.calibration)
        res, preds = evaluate_frozen(model, data, cross, dev, calib)
        seeds.append({"seed": seed, "val_auc": val_auc, "model": model, "calib": calib, "res": res,
                      "preds": preds, "history": hist})
    train_seconds = time.perf_counter() - t_start
    best = (seeds[0] if a.seed_select == "first"            # pre-registered seed, no selection
            else max(seeds, key=lambda s: s["val_auc"]))   # VALIDATION-based selection only
    model, calib = best["model"], best["calib"]

    Path(a.out).mkdir(parents=True, exist_ok=True)
    ck = Path(a.out) / f"{run_id}.pt"
    T = data["train"][0].shape[1]
    torch.save({"format": CKPT_FORMAT, "kind": "head", "backbone": bb["name"], "backbone_state": bb["state"],
                "head": a.head, "head_kwargs": head_kwargs(a, data["train"][1].shape[-1]),
                "head_state": {k: v.cpu() for k, v in model.state_dict().items()},
                "num_frames": T, "img_size": 224, "freq_dim": int(data["train"][1].shape[-1]),
                "freq_extras": bool(meta.get("freq_extras", False)),
                "threshold": calib["threshold"], "temperature": calib["temperature"], "abstain_band": calib["band"],
                "calibrated": calib["method"] != "none",
                "calibration": calib, "metrics": best["res"], "selected_seed": best["seed"],
                "preprocess": meta.get("preprocess"), "feature_cache": str(feats), "trained_on": meta.get("splits", {}),
                "synthetic_fixture": bool(meta.get("synthetic_fixture", False)),
                "model_version": f"veritas-{run_id}", "created_utc": datetime.now(timezone.utc).isoformat()}, ck)

    x1 = data["train"][0][:1].to(dev)
    f1 = data["train"][1][:1].to(dev)
    m1 = data["train"][2][:1].to(dev)
    model.eval()
    head_ms = time_it(lambda: model(x1, f1, m1), 5, 50)
    cost = {}
    if a.cost:
        from .evalutils import deploy_cost
        full = Backbone(bb["name"], pretrained=False)
        full.load_state_dict(bb["state"])
        cost = deploy_cost(VideoModel(full, model.cpu()), T, freq_dim=int(data["train"][1].shape[-1]))

    for s in seeds:
        for name, pr in s["preds"].items():
            np.savez(run_dir / f"pred_seed{s['seed']}_{name.split(':')[0]}.npz", **pr)
    summary = {}
    for split in best["res"]:
        if split == "val":
            continue
        summary[split] = E.summarise_seeds([s["res"][split] for s in seeds])
    config = {**vars(a), "run_id": run_id, "approach": approach, "backbone": bb["name"], "frames": T,
              "feature_meta": {k: v for k, v in meta.items() if k != "splits"}, "torch": torch.__version__,
              "device": str(dev), "platform": platform.platform(), "processor": platform.processor()}
    (run_dir / "config.json").write_text(json.dumps(config, indent=1, default=str))
    (run_dir / "history.json").write_text(json.dumps({s["seed"]: s["history"] for s in seeds}, indent=1))
    metrics = {"selected_seed": best["seed"], "calibration": calib,
               "per_seed": {s["seed"]: {"val_auc": s["val_auc"], **s["res"]} for s in seeds},
               "summary": summary, "train_seconds": train_seconds, "head_params": count_params(model),
               "head_ms_per_video": head_ms, "cost": cost, "checkpoint": str(ck)}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))

    row = {"run_id": run_id, "approach": approach, "backbone": bb["name"], "head": head_desc, "frames": T,
           "dataset": feats.name, "seeds": a.seeds, "head_params": count_params(model),
           "head_ms": round(head_ms, 3), "train_s": round(train_seconds, 1), **cost,
           "val_auc_best": round(best["val_auc"], 4), "temperature": round(calib["temperature"], 3),
           "threshold": round(calib["threshold"], 4), "synthetic": bool(meta.get("synthetic_fixture", False))}
    for split, summ in summary.items():
        key = split.split(":")[0]
        for k, v in summ.items():
            row[f"{key}_{k}"] = f"{v['mean']:.4f}" + (f"±{v['std']:.4f}" if v["n"] > 1 else "")
        row[f"{key}_coverage"] = round(best["res"][split]["abstention"]["coverage"], 4)
    append_results(a.results, row)
    log(json.dumps(row, indent=1))
    log(f"saved {ck}")
    return metrics


if __name__ == "__main__":
    main()
