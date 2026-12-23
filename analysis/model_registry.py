"""Model registry: what the web app may honestly claim about its detector and its research results.

* `active_model()` – status of the configured checkpoint (never loads a random model).
* `research_summary()` – verified numbers read from committed raw result files in results/.
  Nothing is hard-coded; missing results are reported as unavailable.
"""
from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

from django.conf import settings

RESULTS_DIR = Path(settings.BASE_DIR) / "results"


@lru_cache(maxsize=4)
def _card(path: str, mtime: float):
    from ml.inference import InferenceError, checkpoint_card, load_checkpoint
    try:
        _, ck, _ = load_checkpoint(path)
        return {"available": True, "card": checkpoint_card(ck), "reason": ""}
    except InferenceError as exc:
        return {"available": False, "card": None, "reason": str(exc)}


def active_model() -> dict:
    path = settings.MODEL_CHECKPOINT_PATH
    if not path or not Path(path).is_file():
        return {"available": False, "card": None,
                "reason": "No trained checkpoint is configured. Analyses will report 'Model Unavailable' "
                          "instead of producing a result."}
    return _card(path, Path(path).stat().st_mtime)


@lru_cache(maxsize=1)
def _image_card(path, modified, size):
    from ml.image import image_cropper, load_image_model
    from ml.inference import review_band
    try:
        _, ck = load_image_model(path)
        image_cropper(ck)
        return {"available": True, "version": ck["model_version"], "test": ck["metrics"]["test"],
                "detector": ck["detector"], "calibration": dict(
                    ck["calibration"], band=review_band("IMAGE", ck["calibration"]["band"]))}
    except Exception:
        # A corrupt checkpoint must not take down the public landing page.
        return {"available": False}


def active_image_model(*, raise_bundle_errors=False):
    if settings.VERITAS_MODEL_DIR:
        from .multievidence import deployed
        try:
            spec, heads, net = deployed()
            results=json.loads((Path(settings.VERITAS_MODEL_DIR)/"metrics.json").read_text())
            return {"available": True, "multi": True, "version": spec["schema"]+"-"+spec["configuration_sha256"][:10],
                    "results":results,"device":str(next(net.parameters()).device),
                    "legacy":legacy_available(),
                    "branches": list(heads["branches"]), "labels": spec["labels"],
                    "cutoff": spec["minimum"], "scope": spec["datasets"]}
        except Exception:
            if raise_bundle_errors:
                raise
            return {"available": False}
    path = Path(settings.IMAGE_CHECKPOINT_PATH)
    try:
        if path.is_file():
            stat = path.stat()
            return _image_card(str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        pass
    return {"available": False}


def _latest(pattern):
    files = sorted((RESULTS_DIR / "benchmarks").glob(pattern))
    return json.loads(files[-1].read_text()) if files else None


@lru_cache(maxsize=1)
def _research(stamp: float):
    out = {"backbones": [], "models": [], "onnx": [], "env": None, "experiments": [], "sources": [], "headline": {}}
    b = _latest("bench_backbones_*.json")
    if b:
        out["backbones"], out["env"] = b["backbones"], b["env"]
        out["sources"].append("results/benchmarks/bench_backbones_*.json")
    m = _latest("bench_models_*.json")
    if m:
        out["models"] = m["models"]
        out["sources"].append("results/benchmarks/bench_models_*.json")
    o = _latest("bench_onnx_*.json")
    if o:
        out["onnx"] = o["onnx"]
        out["sources"].append("results/benchmarks/bench_onnx_*.json")
    find = lambda key: next((r for r in out["models"] if key in r["model"]), None)
    out["headline"] = {"baseline": find("ResNeXt50"), "proposed": find("EfficientNet-B0 tri-stream")}
    hb, hp = out["headline"]["baseline"], out["headline"]["proposed"]
    if hb and hp:
        out["headline"]["mac_ratio"] = hb["gmacs_per_video"] / hp["gmacs_per_video"]
        out["headline"]["param_ratio"] = hb["params_M"] / hp["params_M"]
        out["headline"]["latency_ratio"] = hb["mean_ms"] / hp["mean_ms"]
    res = RESULTS_DIR / "results.csv"
    if res.exists():
        with open(res, newline="") as f:     # synthetic-fixture runs verify code only: never shown as accuracy
            out["experiments"] = [r for r in csv.DictReader(f) if r.get("synthetic", "False") != "True"]
        out["sources"].append("results/results.csv")
    out["accuracy"] = _accuracy_summary(out["experiments"])
    if out["backbones"]:
        base = next((r for r in out["backbones"] if r["model"] == "resnext50_32x4d"), None)
        for r in out["backbones"]:
            if base:
                r["mac_reduction"] = base["gmacs_per_video"] / r["gmacs_per_video"]
                r["speedup"] = base["mean_ms"] / r["mean_ms"]
        mx = max(r["mean_ms"] for r in out["backbones"])
        for r in out["backbones"]:
            r["bar"] = round(100 * r["mean_ms"] / mx, 1)
    return out


def _mean(cell):
    """'0.8055±0.0070' -> 0.8055 (results.csv stores mean±sd over seeds)."""
    try:
        return float(str(cell).split("±")[0])
    except (TypeError, ValueError):
        return None


def _accuracy_summary(rows) -> dict:
    """Per dataset: number of configurations and the range of mean test AUC (in-domain test split)."""
    by = {}
    for r in rows:
        auc = _mean(r.get("test_roc_auc"))
        if auc is None:
            continue
        name = (r.get("dataset") or "").split("_")[0] or "unknown"
        by.setdefault(name, []).append(auc)
    return {k: {"n": len(v), "min": min(v), "max": max(v)} for k, v in by.items()}


def research_summary() -> dict:
    files = list(RESULTS_DIR.glob("benchmarks/*.json")) + list(RESULTS_DIR.glob("results.csv"))
    stamp = max((f.stat().st_mtime for f in files), default=0.0)
    return _research(stamp)


def legacy_available():
    path=Path(settings.IMAGE_CHECKPOINT_PATH)
    return bool(path.is_file() and _image_card(str(path),path.stat().st_mtime_ns,path.stat().st_size)["available"])
