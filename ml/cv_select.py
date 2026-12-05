"""Grouped k-fold model selection on the TRAINING split (EXP-WDF-CV protocol, docs/EXPERIMENT_REGISTRY.md).

  python -m ml.cv_select configs/cv/wdf_cv.json            # CV on train.npz only, then final runs

Why: with few source videos, one validation split is too noisy to pick epochs and capacity (the
first WildDeepfake runs selected heads whose validation lead did not transfer). Here:

* folds are built from train.npz only, grouped by the `group` column (source video), so sequences of
  one video never sit on both sides of a fold;
* every candidate trains for a FIXED number of epochs (part of the candidate) and is scored by the
  ROC-AUC of its final weights on the held-out fold; the score is the mean over folds;
* per approach, the chosen candidate is the best mean CV AUC; candidates within `tie` of it are
  broken towards the cheapest (fewest epochs, then smallest hidden size, then largest weight decay);
* the final model is retrained on the whole training split with the chosen settings
  (``--fixed-epochs``, deployed seed = first seed); val.npz is used only for calibration, the
  threshold and the abstention band, and test.npz is evaluated once.
Nothing in this module reads val.npz or test.npz.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from . import evaluation as E
from .features import load_split
from .train_head import build_parser, main as train_main, run_seed


def grouped_folds(groups, k: int, seed: int) -> list[np.ndarray]:
    """Assign whole groups to k folds, largest groups first, each to the currently smallest fold."""
    groups = np.asarray(groups)
    uniq, counts = np.unique(groups, return_counts=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    order = order[np.argsort(-counts[order], kind="stable")]
    sizes, assign = np.zeros(k, int), {}
    for i in order:
        f = int(np.argmin(sizes))
        assign[uniq[i]] = f
        sizes[f] += counts[i]
    fold_of = np.array([assign[g] for g in groups])
    return [np.where(fold_of == f)[0] for f in range(k)]


def candidates(spec: dict) -> list[dict]:
    keys = list(spec)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(spec[k] for k in keys))]


def cv_score(feats: Path, base: dict, cand: dict, folds, groups, seed: int, log) -> dict:
    X, F, M, y = load_split(feats / "train.npz")
    argv = []
    for k, v in {**base, **cand}.items():
        argv += [k] if v is True else [k, str(v)]
    a = build_parser().parse_args(["--feats", str(feats)] + argv + ["--fixed-epochs"])
    aucs = []
    for i, held in enumerate(folds):
        tr = np.setdiff1d(np.arange(len(y)), held)
        assert not set(groups[tr]) & set(groups[held]), "group leakage between CV folds"
        data = {"train": (X[tr], F[tr], M[tr], y[tr]), "val": (X[held], F[held], M[held], y[held])}
        _, auc, hist = run_seed(a, seed, data, lambda m: None)
        aucs.append(float(hist[-1]["val_auc"]))
        log(f"  fold {i}: AUC {aucs[-1]:.4f}")
    return {"params": cand, "fold_auc": aucs, "mean_auc": float(np.mean(aucs)), "std_auc": float(np.std(aucs))}


def choose(results: list[dict], tie: float) -> dict:
    best = max(r["mean_auc"] for r in results)
    near = [r for r in results if r["mean_auc"] >= best - tie]
    cost = lambda r: (r["params"].get("--epochs", 0), r["params"].get("--hid", 0), -r["params"].get("--wd", 0))
    return min(near, key=cost)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--var", action="append", default=[], help="KEY=VALUE substitution for ${KEY}")
    ap.add_argument("--skip-final", action="store_true")
    ap.add_argument("--results", default="results")
    ap.add_argument("--checkpoints", default="checkpoints")
    a = ap.parse_args(argv)
    raw = Path(a.config).read_text()
    for kv in a.var:
        k, v = kv.split("=", 1)
        raw = raw.replace("${" + k + "}", v)
    cfg = json.loads(raw)
    out_dir = Path(a.results) / "cv"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"{cfg['name']}.json"
    state = json.loads(out_p.read_text()) if out_p.exists() else {"name": cfg["name"], "protocol": cfg["description"],
                                                                     "k": cfg["k"], "fold_seed": cfg["fold_seed"],
                                                                     "tie": cfg["tie"], "approaches": {}}

    def save():
        out_p.write_text(json.dumps(state, indent=1))

    for name, ap_cfg in cfg["approaches"].items():
        feats = Path(ap_cfg["feats"])
        groups = np.load(feats / "train.npz")["group"]
        folds = grouped_folds(groups, cfg["k"], cfg["fold_seed"])
        st = state["approaches"].setdefault(name, {"feats": str(feats), "base": ap_cfg["base"], "results": [],
                                                    "fold_sizes": [int(len(f)) for f in folds],
                                                    "fold_groups": [int(len(set(groups[f]))) for f in folds]})
        done = {json.dumps(r["params"], sort_keys=True) for r in st["results"]}
        for cand in candidates(ap_cfg["grid"]):
            if json.dumps(cand, sort_keys=True) in done:
                continue
            t0 = time.time()
            print(f"[{name}] {cand}", flush=True)
            r = cv_score(feats, ap_cfg["base"], cand, folds, groups, cfg["cv_seed"], print)
            r["seconds"] = round(time.time() - t0, 1)
            st["results"].append(r)
            save()
            print(f"[{name}] mean CV AUC {r['mean_auc']:.4f} ± {r['std_auc']:.4f}", flush=True)
        st["chosen"] = choose(st["results"], cfg["tie"])
        st["chosen_utc"] = datetime.now(timezone.utc).isoformat()
        save()
        print(f"[{name}] CHOSEN {st['chosen']['params']} mean CV AUC {st['chosen']['mean_auc']:.4f}", flush=True)

    if a.skip_final:
        return state
    for name, st in state["approaches"].items():
        if st.get("final_run"):
            continue
        argv = ["--feats", st["feats"]]
        for k, v in {**st["base"], **st["chosen"]["params"]}.items():
            argv += [k] if v is True else [k, str(v)]
        argv += ["--fixed-epochs", "--seed-select", "first", "--seeds", str(cfg["final_seeds"]), "--tag", f"_cv-{name}",
                 "--results", a.results, "--out", a.checkpoints] + (["--cost"] if cfg.get("cost") else [])
        m = train_main(argv)
        st["final_run"] = m["checkpoint"]
        save()
    return state


if __name__ == "__main__":
    main()
