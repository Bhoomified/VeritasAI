"""Static (calibrated) INT8 post-training quantisation of a trained checkpoint's backbone (EXP-Q1).

  python -m ml.quantize --checkpoint checkpoints/<run>.pt --faces faces/wilddeepfake/<digest> \
      --calib faces/wilddeepfake/<digest>/wilddeepfake_val.csv \
      --eval  faces/wilddeepfake/<digest>/wilddeepfake_test.csv --out results/quantization

What it does
  * exports the checkpoint's frozen backbone (the part that costs >95 % of the compute) to ONNX fp32;
  * quantises it with ONNX Runtime *static* QDQ quantisation (INT8 weights per channel + UINT8
    activations), calibrating activation ranges on face frames from the VALIDATION index only;
  * runs fp32 and INT8 backbones over every strip of the evaluation index, feeds both feature sets
    through the SAME trained head, applies the checkpoint's validation-fitted calibration and
    decision rule, and reports AUC, |delta logit|, decision agreement, size and interleaved latency.
The checkpoint, threshold and abstention band are frozen beforehand; nothing is tuned on --eval.
Quantised models are written under --work (ignored by git); only the JSON summary is kept.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from . import evaluation as E
from .benchmark import env_info, export_onnx, latency
from .faces import freq_features, load_strip
from .inference import ResultState, decide, load_checkpoint


def _rows(index_csv):
    return list(csv.DictReader(open(index_csv)))


def _strip(faces_dir, row, size):
    x = load_strip(Path(faces_dir) / f"{row['uid']}.jpg", size)             # [T,S,S,3] uint8
    T = x.shape[0]
    m = row.get("mask") or "1" * T
    mask = np.array([c == "1" for c in m[:T]] + [False] * max(0, T - len(m)))
    return x, mask


class _Calib:
    """onnxruntime CalibrationDataReader over validation strips (one strip = one batch of T frames)."""

    def __init__(self, faces_dir, rows, size, name):
        self.it = (({name: (_strip(faces_dir, r, size)[0].transpose(0, 3, 1, 2).astype(np.float32) / 255)})
                   for r in rows)

    def get_next(self):
        return next(self.it, None)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--faces", required=True)
    ap.add_argument("--calib", required=True, help="VALIDATION index csv (activation ranges)")
    ap.add_argument("--eval", required=True, help="evaluation index csv (read once, frozen model)")
    ap.add_argument("--n-calib", type=int, default=64, help="validation strips used for calibration")
    ap.add_argument("--method", default="minmax", choices=["minmax", "percentile", "entropy"])
    ap.add_argument("--op-types", default="", help="comma list of ONNX op types to quantise (default: all supported)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--work", default="results/runs/quant")
    ap.add_argument("--out", default="results/quantization")
    a = ap.parse_args(argv)

    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    torch.set_num_threads(a.threads)
    model, ck, _ = load_checkpoint(a.checkpoint, torch.device("cpu"))
    S = int(ck.get("img_size", 224))
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    p32, ppre, p8 = (work / "backbone_fp32.onnx", work / "backbone_fp32_pre.onnx",
                     work / f"backbone_int8_static_{a.method}{a.tag}.onnx")
    bb = model.backbone
    export_onnx(_BB(bb).eval(), (torch.rand(16, 3, S, S),), str(p32), ["frames"])
    import onnx
    m = onnx.load(str(p32))
    m.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "N"
    for o in m.graph.output:
        o.type.tensor_type.shape.dim[0].dim_param = "N"
    onnx.save(m, str(p32))
    quant_pre_process(str(p32), str(ppre))

    cal_rows = _rows(a.calib)
    rng = np.random.default_rng(a.seed)
    pick = [cal_rows[i] for i in sorted(rng.choice(len(cal_rows), min(a.n_calib, len(cal_rows)), replace=False))]
    t0 = time.perf_counter()
    quantize_static(str(ppre), str(p8), _Calib(a.faces, pick, S, "frames"), quant_format=QuantFormat.QDQ,
                    per_channel=True, weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
                    calibrate_method={"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
                                      "entropy": CalibrationMethod.Entropy}[a.method],
                    op_types_to_quantize=[t for t in a.op_types.split(",") if t] or None)
    quant_s = time.perf_counter() - t0

    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = {"fp32": ort.InferenceSession(str(p32), so, providers=["CPUExecutionProvider"]),
            "int8": ort.InferenceSession(str(p8), so, providers=["CPUExecutionProvider"])}
    cal = ck.get("calibration", {})
    A, B = float(cal.get("a", 1.0)), float(cal.get("b", 0.0))
    thr, band = float(ck["threshold"]), float(ck["abstain_band"])

    logits = {k: [] for k in sess}
    ys = []
    with torch.inference_mode():
        for r in _rows(a.eval):
            x, mask = _strip(a.faces, r, S)
            fq = torch.from_numpy(freq_features(x))[None]
            mk = torch.from_numpy(mask)[None]
            inp = x.transpose(0, 3, 1, 2).astype(np.float32) / 255
            for k, s in sess.items():
                f = torch.from_numpy(s.run(None, {"frames": inp})[0])[None]
                logits[k].append(float(model.head(f, fq, mk)[0].reshape(-1)[0]))
            ys.append(int(r["label"]))
    y = np.array(ys)
    out = {}
    states = {}
    for k, lg in logits.items():
        lg = np.array(lg)
        p = 1 / (1 + np.exp(-(A * lg + B)))
        states[k] = [decide(float(pi), thr, band, 1.0).value for pi in p]
        decided = np.array([s in (ResultState.LIKELY_AUTHENTIC.value, ResultState.LIKELY_MANIPULATED.value) for s in states[k]])
        out[k] = {"auc": float(E.classification_report(y, p, thr)["roc_auc"]), "auc_ci95": E.bootstrap_ci(y, p, "roc_auc", seed=0),
                  "coverage": float(decided.mean()),
                  "selective_risk": float(((p[decided] >= thr) != y[decided]).mean()) if decided.any() else None}
    d = np.abs(np.array(logits["int8"]) - np.array(logits["fp32"]))
    agree = float(np.mean([s == t for s, t in zip(states["fp32"], states["int8"])]))

    feed = {"frames": np.random.default_rng(1).random((16, 3, S, S), dtype=np.float32)}
    rounds = {k: [] for k in sess}
    for i in range(a.rounds):
        for k in (list(sess) if i % 2 == 0 else list(sess)[::-1]):
            rounds[k].append(latency(lambda s=sess[k]: s.run(None, feed), 3, a.repeats)["mean_ms"])
    res = {"experiment": "EXP-Q1 static INT8 PTQ of the backbone", "utc": datetime.now(timezone.utc).isoformat(),
           "env": env_info(a.threads), "checkpoint": Path(a.checkpoint).name, "backbone": ck["backbone"],
           "head": ck["head"], "calibration_index": Path(a.calib).name, "n_calibration_strips": len(pick),
           "calibration_method": a.method, "op_types": a.op_types or "all", "eval_index": Path(a.eval).name, "n_eval": int(len(y)),
           "quantization_seconds": round(quant_s, 1),
           "size_MB": {"fp32": p32.stat().st_size / 1e6, "int8": p8.stat().st_size / 1e6},
           "latency_backbone_16_frames_ms": {k: {"mean_of_rounds": statistics.fmean(v), "sd_of_rounds": statistics.pstdev(v),
                                                 "rounds": v} for k, v in rounds.items()},
           "metrics": out, "abs_logit_diff": {"mean": float(d.mean()), "p95": float(np.percentile(d, 95)), "max": float(d.max())},
           "decision_agreement": agree,
           "note": "threshold/band/calibration are the checkpoint's validation-fitted values; head runs in PyTorch fp32"}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    p = Path(a.out) / f"quant_static_{a.method}{a.tag}_{Path(a.eval).stem}_{Path(a.checkpoint).stem}.json"
    p.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("size_MB", "metrics", "abs_logit_diff", "decision_agreement")}, indent=1, default=float))
    print({k: round(v["mean_of_rounds"], 1) for k, v in res["latency_backbone_16_frames_ms"].items()}, "ms; saved", p)
    return res


class _BB(torch.nn.Module):
    def __init__(self, bb):
        super().__init__()
        self.bb = bb

    def forward(self, frames):
        return self.bb(frames)


if __name__ == "__main__":
    main()
