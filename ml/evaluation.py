"""Unified evaluation protocol used by every VeritasAI approach (A, B, C, D).

Everything here is a pure function of (labels, scores) so it can be unit-tested
and reused by training scripts, the report generator and the paper tables.

Conventions
-----------
* label 1 = FAKE (manipulated), 0 = REAL (authentic); "positive" = FAKE.
* `p` is P(FAKE); thresholds are always chosen on VALIDATION data.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             roc_auc_score, roc_curve)


# --------------------------------------------------------------------------- thresholds
def youden_threshold(y, p) -> float:
    """Threshold maximising TPR-FPR on validation data (0.5 if one class only)."""
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, p)
    thr = np.where(np.isinf(thr), 1.0, thr)
    return float(np.clip(thr[np.argmax(tpr - fpr)], 1e-4, 1 - 1e-4))


def eer(y, p) -> float:
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y, p)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)


# --------------------------------------------------------------------------- classification metrics
def classification_report(y, p, threshold: float = 0.5) -> dict:
    """All threshold-dependent and ranking metrics required by the Phase 2 protocol."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    div = lambda a, b: float(a / b) if b else float("nan")
    out = {
        "n": int(len(y)), "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
        "threshold": float(threshold),
        "accuracy": div(tp + tn, len(y)),
        "balanced_accuracy": np.nanmean([div(tp, tp + fn), div(tn, tn + fp)]).item(),
        "precision": div(tp, tp + fp),
        "recall": div(tp, tp + fn), "sensitivity": div(tp, tp + fn),
        "specificity": div(tn, tn + fp),
        "fpr": div(fp, fp + tn), "fnr": div(fn, fn + tp),
        "f1": div(2 * tp, 2 * tp + fp + fn),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "roc_auc": float("nan"), "pr_auc": float("nan"), "eer": float("nan"),
    }
    if len(np.unique(y)) == 2:
        out["roc_auc"] = float(roc_auc_score(y, p))
        out["pr_auc"] = float(average_precision_score(y, p))
        out["eer"] = eer(y, p)
    out.update(calibration_report(y, p))
    return out


# --------------------------------------------------------------------------- calibration
def expected_calibration_error(y, p, bins: int = 15) -> float:
    """Binary ECE on P(FAKE) with equal-width bins (Guo et al., 2017 use the max-prob form;
    for binary tasks the two are equivalent up to binning of the complementary side)."""
    y = np.asarray(y).astype(float)
    p = np.asarray(p, dtype=float)
    if len(y) == 0:
        return float("nan")
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def reliability_curve(y, p, bins: int = 10):
    y = np.asarray(y).astype(float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    conf, acc, count = [], [], []
    for b in range(bins):
        m = idx == b
        conf.append(float(p[m].mean()) if m.any() else float("nan"))
        acc.append(float(y[m].mean()) if m.any() else float("nan"))
        count.append(int(m.sum()))
    return {"bin_edges": edges.tolist(), "mean_predicted": conf, "fraction_fake": acc, "count": count}


def calibration_report(y, p) -> dict:
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), 0, 1)
    if len(y) == 0:
        return {"ece": float("nan"), "brier": float("nan")}
    return {"ece": expected_calibration_error(y, p), "brier": float(brier_score_loss(y, p, pos_label=1))}


def fit_temperature(logits, y, grid=None) -> float:
    """Temperature scaling (Guo et al., 2017) for a single binary logit.

    Minimises validation NLL of sigmoid(z / T). A dense 1-D search in log-space is used
    instead of LBFGS: it is deterministic, dependency-free and exact enough for one scalar.
    """
    z = np.asarray(logits, dtype=float)
    y = np.asarray(y).astype(float)
    if len(np.unique(y)) < 2 or len(z) < 4:
        return 1.0
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 400)) if grid is None else grid

    def nll(t):
        q = z / t
        # numerically stable BCE-with-logits
        return float(np.mean(np.maximum(q, 0) - q * y + np.log1p(np.exp(-np.abs(q)))))

    losses = [nll(t) for t in grid]
    return float(grid[int(np.argmin(losses))])


def fit_platt(logits, y, l2=1e-3):
    """Platt scaling p = sigmoid(a*z + b) fitted by validation NLL (Platt, 1999).

    Unlike temperature scaling it can also correct a shifted bias, which matters when the
    detector was trained with class weighting (pos_weight changes the implicit prior).
    A tiny L2 penalty keeps `a` finite on perfectly separable validation sets.
    Returns (a, b); falls back to (1, 0) when validation has one class only.
    """
    from scipy.optimize import minimize
    z = np.asarray(logits, dtype=float)
    y = np.asarray(y).astype(float)
    if len(np.unique(y)) < 2 or len(z) < 4:
        return 1.0, 0.0

    def f(w):
        q = w[0] * z + w[1]
        nll = np.mean(np.maximum(q, 0) - q * y + np.log1p(np.exp(-np.abs(q))))
        return nll + l2 * w[0] ** 2

    r = minimize(f, x0=np.array([1.0, 0.0]), method="L-BFGS-B", bounds=[(1e-3, 1e3), (-1e3, 1e3)])
    return float(r.x[0]), float(r.x[1])


def apply_calibration(logits, calib: dict):
    """calib = {'method': 'platt', 'a':.., 'b':..} or {'method': 'temperature', 'temperature': T} or {}."""
    z = np.asarray(logits, dtype=float)
    if calib.get("method") == "platt":
        return sigmoid(calib["a"] * z + calib["b"])
    return sigmoid(z / calib.get("temperature", 1.0))


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    return 1.0 / (1.0 + np.exp(-z))


def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


# --------------------------------------------------------------------------- selective classification
def risk_coverage(y, p, threshold: float = 0.5, coverages=(1.0, 0.9, 0.8, 0.7, 0.5)) -> dict:
    """Selective risk (error rate on accepted samples) when abstaining on the least
    confident fraction (Geifman & El-Yaniv, 2017). Confidence = |p - threshold| scaled."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    if len(y) == 0:
        return {}
    conf = np.where(p >= threshold, (p - threshold) / max(1 - threshold, 1e-9),
                    (threshold - p) / max(threshold, 1e-9))
    order = np.argsort(-conf)
    correct = ((p >= threshold).astype(int) == y)[order]
    out = {}
    for c in coverages:
        k = max(1, int(math.ceil(c * len(y))))
        out[f"risk@{c:.2f}"] = float(1 - correct[:k].mean())
    # area under risk-coverage curve
    cum_risk = 1 - np.cumsum(correct) / np.arange(1, len(y) + 1)
    out["aurc"] = float(cum_risk.mean())
    return out


@dataclass
class AbstentionPolicy:
    """Abstain when the calibrated probability lies within `band` of the decision threshold."""
    threshold: float = 0.5
    band: float = 0.1

    def accept(self, p):
        return np.abs(np.asarray(p, dtype=float) - self.threshold) >= self.band

    def evaluate(self, y, p) -> dict:
        y = np.asarray(y).astype(int)
        p = np.asarray(p, dtype=float)
        acc_mask = self.accept(p)
        cov = float(acc_mask.mean()) if len(p) else float("nan")
        if acc_mask.any():
            err = float((((p[acc_mask] >= self.threshold).astype(int)) != y[acc_mask]).mean())
        else:
            err = float("nan")
        return {"coverage": cov, "abstention_rate": 1 - cov if cov == cov else float("nan"),
                "selective_risk": err, "band": self.band, "threshold": self.threshold}


def fit_abstention_band(y, p, threshold: float, target_risk: float = 0.1,
                        candidates=np.linspace(0.0, 0.4, 41)) -> float:
    """Smallest band whose validation selective risk is <= target_risk (maximises coverage)."""
    for b in candidates:
        r = AbstentionPolicy(threshold, float(b)).evaluate(y, p)
        if r["selective_risk"] == r["selective_risk"] and r["selective_risk"] <= target_risk and r["coverage"] > 0:
            return float(b)
    return float(candidates[-1])


# --------------------------------------------------------------------------- uncertainty
def bootstrap_ci(y, p, metric="roc_auc", n=1000, seed=0, threshold=0.5, alpha=0.05):
    """Percentile bootstrap CI for any key of classification_report (video-level resampling)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        vals.append(classification_report(y[i], p[i], threshold)[metric])
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2)))


def summarise_seeds(reports: list[dict], keys=("roc_auc", "pr_auc", "accuracy", "f1", "eer", "ece", "brier")):
    """mean / std over seeds for the paper tables."""
    out = {}
    for k in keys:
        v = np.array([r[k] for r in reports if k in r], dtype=float)
        if len(v):
            out[k] = {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v)), "n": int(len(v))}
    return out
