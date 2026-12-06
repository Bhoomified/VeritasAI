"""Per-manipulation-method test AUC of finished runs (analysis only, nothing is fitted).

  python -m ml.per_method --runs results/runs/<run_id> [...] --out results/per_method_ffpp.json

For each fake method, AUC = method's fakes vs ALL real test videos, computed per seed from the saved
test predictions (results/runs/<run>/pred_seed*_test.npz, same order as the feature cache's test.npz),
then mean ± sd over seeds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def per_method(run_dir: Path) -> dict:
    cfg = json.loads((run_dir / "config.json").read_text())
    feats = Path(cfg["feats"])
    meta = np.load(feats / "test.npz")
    methods, y = meta["method"].astype(str), meta["y"].astype(int)
    out = {}
    for pf in sorted(run_dir.glob("pred_seed*_test.npz")):
        d = np.load(pf)
        if not np.array_equal(d["y"].astype(int), y):
            raise ValueError(f"{pf}: label order differs from {feats}/test.npz")
        for m in sorted(set(methods[y == 1])):
            sel = (y == 0) | (methods == m)
            out.setdefault(m, []).append(float(roc_auc_score(y[sel], d["p"][sel])))
    return {"run": run_dir.name, "feats": str(feats),
            "n_real": int((y == 0).sum()), "n_fake_per_method": {m: int(((methods == m) & (y == 1)).sum()) for m in out},
            "auc": {m: {"mean": float(np.mean(v)), "sd": float(np.std(v)), "per_seed": v} for m, v in out.items()}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = [per_method(Path(r)) for r in a.runs]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    for r in res:
        print(r["run"][:70], {m: round(v["mean"], 3) for m, v in r["auc"].items()})
    return res


if __name__ == "__main__":
    main()
