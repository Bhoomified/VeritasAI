"""Fuzzy-integral fusion of the tri-stream model's per-stream scores (EXP-FZ1, post-hoc analysis).

  python -m ml.fuzzy_fusion --checkpoint checkpoints/<..._fusion-..._cv-C>.pt --out results/fusion

Question: does a fuzzy-measure fusion of the three auxiliary stream classifiers (appearance, temporal,
frequency) beat or explain the learned gate?  The trained Approach-C checkpoint is frozen; only its
per-stream sigmoid scores are used. Every fuzzy measure is fitted on VALIDATION scores only; the
test split is scored once per method at the end.

Methods
  gated     the checkpoint's own fused output (reference)
  mean      arithmetic mean of the three stream scores
  sugeno    Choquet integral w.r.t. a Sugeno lambda-measure whose densities are the streams' validation
            AUC above chance (g_i proportional to max(AUC_i - 0.5, 0), scaled to sum 1.2); lambda solved
            from prod(1 + lambda g_i) = 1 + lambda
  choquet   Choquet integral w.r.t. a general monotone fuzzy measure on the 2^3 subsets, chosen by
            maximising validation AUC over --samples random monotone measures (seeded)
For the fitted general measure the Shapley importance and the pairwise interaction indices are reported:
they are properties of the fitted measure, not causal statements about manipulations.
"""
from __future__ import annotations

import argparse
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from . import evaluation as E
from .features import load_split
from .inference import load_checkpoint

STREAMS = ("appearance", "motion", "frequency")
SUBSETS = [frozenset(c) for r in range(1, 4) for c in itertools.combinations(range(3), r)]


def choquet(x: np.ndarray, mu: dict) -> np.ndarray:
    """Discrete Choquet integral of rows of x in [0,1]^3 w.r.t. fuzzy measure mu (subset -> [0,1])."""
    order = np.argsort(-x, axis=1)
    xs = np.take_along_axis(x, order, 1)
    xs = np.concatenate([xs, np.zeros((len(x), 1))], 1)
    out = np.zeros(len(x))
    for i in range(len(x)):
        acc = 0.0
        for k in range(3):
            acc += (xs[i, k] - xs[i, k + 1]) * mu[frozenset(order[i, : k + 1].tolist())]
        out[i] = acc
    return out


def sugeno_lambda(g) -> float:
    """Solve prod(1 + lam g_i) = 1 + lam for lam > -1, lam != 0 (bisection)."""
    g = np.asarray(g, float)
    s = g.sum()
    if abs(s - 1) < 1e-9:
        return 0.0
    f = lambda lam: np.prod(1 + lam * g) - 1 - lam
    lo, hi = (-1 + 1e-9, -1e-9) if s > 1 else (1e-9, 1e6)
    for _ in range(200):
        mid = (lo + hi) / 2
        if np.sign(f(mid)) == np.sign(f(lo)):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def sugeno_measure(g) -> dict:
    lam = sugeno_lambda(g)
    mu = {}
    for S in SUBSETS:
        if abs(lam) < 1e-12:
            mu[S] = float(sum(g[i] for i in S))
        else:
            mu[S] = float((np.prod([1 + lam * g[i] for i in S]) - 1) / lam)
    mu[frozenset(range(3))] = 1.0
    return mu


def random_measure(rng) -> dict:
    """Uniform-ish random monotone measure with mu(full) = 1."""
    s = rng.random(3)
    pairs = {}
    for a, b in itertools.combinations(range(3), 2):
        lo = max(s[a], s[b])
        pairs[frozenset((a, b))] = lo + rng.random() * (1 - lo)
    mu = {frozenset([i]): float(s[i]) for i in range(3)}
    mu.update({k: float(v) for k, v in pairs.items()})
    mu[frozenset(range(3))] = 1.0
    return mu


def shapley(mu) -> list[float]:
    from math import factorial
    n, full = 3, list(range(3))
    out = []
    for i in full:
        v = 0.0
        others = [j for j in full if j != i]
        for r in range(0, n):
            for T in itertools.combinations(others, r):
                T = frozenset(T)
                w = factorial(n - len(T) - 1) * factorial(len(T)) / factorial(n)
                v += w * (mu.get(T | {i}, 0.0) - (mu.get(T, 0.0) if T else 0.0))
        out.append(v)
    return out


def interaction(mu, i, j) -> float:
    """Murofushi-Soneda pairwise interaction index for n = 3."""
    k = [x for x in range(3) if x not in (i, j)][0]
    m = lambda S: mu.get(frozenset(S), 0.0) if S else 0.0
    t0 = m({i, j}) - m({i}) - m({j}) + 0.0
    t1 = m({i, j, k}) - m({i, k}) - m({j, k}) + m({k})
    return 0.5 * t0 + 0.5 * t1


def _scores(model, path):
    X, F, M, y = load_split(path)
    with torch.inference_mode():
        logit, extra = model.head(X, F, M)
    return torch.sigmoid(extra["stream_logits"]).numpy(), torch.sigmoid(logit).numpy(), y.numpy().astype(int)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--feats", default="", help="feature cache (default: the checkpoint's)")
    ap.add_argument("--samples", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/fusion")
    a = ap.parse_args(argv)
    model, ck, _ = load_checkpoint(a.checkpoint, torch.device("cpu"))
    if ck.get("head") != "fusion" and not str(ck.get("head", "")).startswith("fusion"):
        raise SystemExit("needs an Approach-C (fusion) checkpoint")
    feats = Path(a.feats or ck["feature_cache"])
    sv, gv, yv = _scores(model, feats / "val.npz")
    auc = lambda y, p: float(E.classification_report(y, p, 0.5)["roc_auc"])

    stream_val_auc = [auc(yv, sv[:, i]) for i in range(3)]
    g = np.maximum(np.array(stream_val_auc) - 0.5, 0)
    g = 1.2 * g / g.sum() if g.sum() > 0 else np.full(3, 0.4)
    measures = {"sugeno": sugeno_measure(g)}
    rng = np.random.default_rng(a.seed)
    best, best_auc = None, -1.0
    for _ in range(a.samples):
        mu = random_measure(rng)
        v = auc(yv, choquet(sv, mu))
        if v > best_auc:
            best, best_auc = mu, v
    measures["choquet"] = best

    fusers = {"gated": lambda s, gp: gp, "mean": lambda s, gp: s.mean(1)}
    for k, mu in measures.items():
        fusers[k] = (lambda mu: lambda s, gp: choquet(s, mu))(mu)
    val = {k: auc(yv, f(sv, gv)) for k, f in fusers.items()}

    # ---- everything above is frozen; test is scored once per method ----
    st, gt, yt = _scores(model, feats / "test.npz")
    test = {}
    for k, f in fusers.items():
        p = f(st, gt)
        test[k] = {"auc": auc(yt, p), "auc_ci95": E.bootstrap_ci(yt, p, "roc_auc", seed=0)}
    stream_test_auc = [auc(yt, st[:, i]) for i in range(3)]
    ser = lambda mu: {"+".join(STREAMS[i][0] for i in sorted(S)): round(v, 4) for S, v in sorted(mu.items(), key=lambda kv: (len(kv[0]), sorted(kv[0])))}
    res = {"experiment": "EXP-FZ1 fuzzy-integral fusion of stream scores", "utc": datetime.now(timezone.utc).isoformat(),
           "checkpoint": Path(a.checkpoint).name, "feature_cache": str(feats), "n_val": int(len(yv)), "n_test": int(len(yt)),
           "stream_val_auc": dict(zip(STREAMS, stream_val_auc)), "stream_test_auc": dict(zip(STREAMS, stream_test_auc)),
           "sugeno_densities": dict(zip(STREAMS, g.tolist())), "sugeno_lambda": sugeno_lambda(g),
           "measures": {k: ser(mu) for k, mu in measures.items()},
           "shapley": {k: dict(zip(STREAMS, shapley(mu))) for k, mu in measures.items()},
           "interaction": {k: {f"{STREAMS[i][0]}{STREAMS[j][0]}": interaction(mu, i, j) for i, j in itertools.combinations(range(3), 2)}
                           for k, mu in measures.items()},
           "val_auc": val, "test": test, "samples": a.samples, "seed": a.seed,
           "protocol": "measures fitted on validation only; test scored once per method after fitting"}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    p = Path(a.out) / f"fuzzy_{Path(a.checkpoint).stem}.json"
    p.write_text(json.dumps(res, indent=1, default=float))
    for k in fusers:
        print(f"{k:8s} val AUC {val[k]:.4f}  test AUC {test[k]['auc']:.4f}  CI {test[k]['auc_ci95']}")
    print("shapley", res["shapley"], "\nsaved", p)
    return res


if __name__ == "__main__":
    main()
