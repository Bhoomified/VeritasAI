"""Config-driven experiment runner (a deterministic "experiment agent").

  python -m ml.experiments configs/experiments/stage5_backbone_temporal.json --var DATA=/kaggle/working
  python -m ml.experiments configs/experiments/stage7_ablations.json --dry-run

Config schema:
  {"name": str, "description": str,
   "vars": {"DATA": "default"},                      # ${DATA} substituted everywhere, override with --var
   "defaults": {"--epochs": 40, ...},                # train_head CLI flags shared by all runs
   "grid": {"--feats": [...], "--head": [...]},      # optional cartesian product
   "runs": [{"--head": "gru", "--tag": "_x"}, ...]}  # explicit runs (each merged over defaults)
Every run calls ml.train_head.main in-process, so results land in the same results/ tables.
A run whose (config-name, args) hash already appears in results/experiments_done.jsonl is skipped,
which makes long grids resumable after a Kaggle/Colab disconnect.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
from pathlib import Path


def expand(cfg, overrides):
    vars_ = {**cfg.get("vars", {}), **overrides}
    sub = lambda v: re.sub(r"\$\{(\w+)\}", lambda m: str(vars_[m.group(1)]), v) if isinstance(v, str) else v
    runs = []
    grid = cfg.get("grid", {})
    combos = [dict(zip(grid, vals)) for vals in itertools.product(*grid.values())] if grid else [{}]
    explicit = cfg.get("runs") or [{}]
    for g in combos:
        for r in explicit:
            args = {**cfg.get("defaults", {}), **g, **r}
            runs.append({k: (sub(v) if not isinstance(v, list) else [sub(x) for x in v]) for k, v in args.items()})
    return runs


def to_argv(args):
    argv = []
    for k, v in args.items():
        if v is False or v is None:
            continue
        argv.append(k)
        if v is True:
            continue
        argv += [str(x) for x in v] if isinstance(v, list) else [str(v)]
    return argv


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--var", action="append", default=[], help="KEY=VALUE substitution")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--results", default="results")
    ap.add_argument("--shard", default="0/1", help="i/n: run only runs with index %% n == i (parallel workers)")
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text())
    runs = expand(cfg, dict(v.split("=", 1) for v in a.var))
    done_p = Path(a.results) / "experiments_done.jsonl"
    done = {json.loads(l)["hash"] for l in done_p.read_text().splitlines()} if done_p.exists() else set()
    print(f"{cfg['name']}: {len(runs)} runs")
    from .train_head import main as train
    si, sn = map(int, a.shard.split("/"))
    for i, r in enumerate(runs):
        if i % sn != si:
            continue
        r.setdefault("--results", a.results)
        argv_ = to_argv(r)
        h = hashlib.sha256((cfg["name"] + " ".join(argv_)).encode()).hexdigest()[:16]
        status = "skip (done)" if h in done else ("dry-run" if a.dry_run else "run")
        print(f"[{i + 1}/{len(runs)}] {status}: python -m ml.train_head {' '.join(argv_)}")
        if status != "run":
            continue
        m = train(argv_)
        done_p.parent.mkdir(parents=True, exist_ok=True)
        with open(done_p, "a") as f:
            f.write(json.dumps({"hash": h, "config": cfg["name"], "argv": argv_, "checkpoint": m["checkpoint"]}) + "\n")
    return runs


if __name__ == "__main__":
    main()
