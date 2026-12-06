"""Computational benchmarks for the paper (methodology in docs/EXPERIMENT_REGISTRY.md).

  python -m ml.benchmark --suite backbones                 # params / GMACs / CPU latency per backbone
  python -m ml.benchmark --suite models                    # full detectors incl. tri-stream + ResNeXt-LSTM
  python -m ml.benchmark --suite onnx                      # PyTorch vs ONNX Runtime vs dynamic INT8 + parity
  python -m ml.benchmark --suite preprocess --video x.mp4  # decode + face detection + crop latency
  python -m ml.benchmark --suite all --out results/benchmarks

Conventions
  * "GFLOPs" are reported as GMACs (multiply-accumulates / 1e9), the convention used by
    torchvision/EfficientNet papers; FLOPs = 2 x MACs. Counted with torch.utils.flop_counter.
  * Latency = NEURAL NETWORK ONLY for one video of T frames (default 16 x 3 x 224 x 224),
    batch = 1 video, float32, torch.set_num_threads(--threads), after warm-up; mean, std,
    p50, p95 over --repeats timed runs. Preprocessing is measured separately.
  * Weights are random for cost measurement: cost does not depend on the weight values.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from .model import LSTMClassifier, ModelConfig
from .nets import Backbone, VideoModel, build_head, count_params

DEFAULT_BACKBONES = ["mobilenet_v3_small", "mobilenet_v3_large", "shufflenet_v2_x1_0", "efficientnet_b0",
                     "efficientnet_b4", "resnext50_32x4d"]


def gmacs(model, *inp):
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(*inp)
    return fc.get_total_flops() / 2e9


def latency(fn, warmup=3, repeats=20):
    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        ts = []
        for _ in range(repeats):
            t = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t) * 1000)
    ts_sorted = sorted(ts)
    return {"mean_ms": statistics.fmean(ts), "std_ms": statistics.pstdev(ts),
            "p50_ms": float(np.percentile(ts_sorted, 50)), "p95_ms": float(np.percentile(ts_sorted, 95)),
            "min_ms": ts_sorted[0], "repeats": repeats, "warmup": warmup}


def env_info(threads):
    import cv2
    import onnxruntime
    cpu = ""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        cpu = platform.processor()
    return {"utc": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(), "cpu": cpu,
            "logical_cpus": __import__("os").cpu_count(), "torch_threads": threads, "torch": torch.__version__,
            "onnxruntime": onnxruntime.__version__, "opencv": cv2.__version__, "python": platform.python_version()}


class ResNeXtLSTM(torch.nn.Module):
    """Original Phase-1 architecture (ResNeXt50 features -> 2-layer BiLSTM, hidden 256)."""

    def __init__(self):
        super().__init__()
        self.backbone = Backbone("resnext50_32x4d", pretrained=False)
        self.lstm = LSTMClassifier(ModelConfig())

    def forward(self, frames, freq=None):
        B, T = frames.shape[:2]
        return self.lstm(self.backbone(frames.flatten(0, 1)).view(B, T, -1))


def build_models():
    eb0 = lambda: Backbone("efficientnet_b0", pretrained=False)
    out = {
        "ResNeXt50-BiLSTM (Phase-1 baseline)": ResNeXtLSTM(),
        "EfficientNet-B0 + GRU (Approach B)": None,
        "EfficientNet-B0 tri-stream gated fusion (Approach C)": None,
        "MobileNetV3-Large tri-stream gated fusion (Approach C, light)": None,
    }
    b = eb0()
    out["EfficientNet-B0 + GRU (Approach B)"] = VideoModel(b, build_head("gru", b.dim))
    b = eb0()
    out["EfficientNet-B0 tri-stream gated fusion (Approach C)"] = VideoModel(b, build_head("fusion", b.dim, freq_dim=64))
    b = Backbone("mobilenet_v3_large", pretrained=False)
    out["MobileNetV3-Large tri-stream gated fusion (Approach C, light)"] = VideoModel(b, build_head("fusion", b.dim, freq_dim=64))
    return out


def suite_backbones(a):
    rows = []
    x = torch.rand(a.frames, 3, a.size, a.size)
    for name in a.backbones:
        m = Backbone(name, pretrained=False).eval()
        r = {"model": name, "params_M": count_params(m) / 1e6, "gmacs_per_video": gmacs(m, x),
             "feature_dim": m.dim, **latency(lambda: m(x), a.warmup, a.repeats)}
        rows.append(r)
        print(f"{name:24s} {r['params_M']:7.2f}M {r['gmacs_per_video']:8.2f} GMAC {r['mean_ms']:8.1f}±{r['std_ms']:.1f} ms "
              f"(p95 {r['p95_ms']:.1f})")
    return rows


def suite_models(a):
    rows = []
    v = torch.rand(1, a.frames, 3, a.size, a.size)
    f = torch.zeros(1, a.frames, 64)
    for name, m in build_models().items():
        m.eval()
        head = getattr(m, "head", getattr(m, "lstm", None))
        r = {"model": name, "params_M": count_params(m) / 1e6,
             "head_params_M": count_params(head) / 1e6 if head is not None else None,
             "gmacs_per_video": gmacs(m, v, f), **latency(lambda: m(v, f), a.warmup, a.repeats)}
        if head is not None:
            feats = torch.rand(1, a.frames, m.backbone.dim)
            r["head_only_ms"] = latency(lambda: head(feats, f) if hasattr(m, "head") else head(feats), 5, 50)["mean_ms"]
        rows.append(r)
        print(f"{name:60s} {r['params_M']:6.2f}M {r['gmacs_per_video']:7.2f} GMAC {r['mean_ms']:8.1f}±{r['std_ms']:.1f} ms")
    return rows


def export_onnx(model, inputs, path, names):
    kw = dict(input_names=names, output_names=["logit"], opset_version=17)
    try:
        torch.onnx.export(model, inputs, path, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(model, inputs, path, **kw)


def suite_onnx(a, model=None, label="EfficientNet-B0 tri-stream gated fusion (Approach C)"):
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    out_dir = Path(a.out) / "onnx"
    out_dir.mkdir(parents=True, exist_ok=True)
    if model is None:
        model = build_models()[label]
    model.eval()
    v = torch.rand(1, a.frames, 3, a.size, a.size)
    f = torch.randn(1, a.frames, 64)
    with torch.no_grad():
        ref = model(v, f).numpy()
    p32 = out_dir / "model_fp32.onnx"
    export_onnx(model, (v, f), str(p32), ["frames", "freq"])
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    feed = {"frames": v.numpy(), "freq": f.numpy()}
    rows = [{"runtime": "PyTorch eager fp32", "model": label, **latency(lambda: model(v, f), a.warmup, a.repeats),
             "max_abs_logit_diff": 0.0, "size_MB": sum(p.numel() for p in model.parameters()) * 4 / 1e6}]
    s32 = ort.InferenceSession(str(p32), so, providers=["CPUExecutionProvider"])
    o32 = s32.run(None, feed)[0]
    rows.append({"runtime": "ONNX Runtime fp32 (ORT_ENABLE_ALL)", "model": label,
                 **latency(lambda: s32.run(None, feed), a.warmup, a.repeats),
                 "max_abs_logit_diff": float(np.abs(o32 - ref).max()), "size_MB": p32.stat().st_size / 1e6})
    p8 = out_dir / "model_int8_dynamic.onnx"
    try:
        quantize_dynamic(str(p32), str(p8), weight_type=QuantType.QInt8)
        s8 = ort.InferenceSession(str(p8), so, providers=["CPUExecutionProvider"])
        o8 = s8.run(None, feed)[0]
        rows.append({"runtime": "ONNX Runtime dynamic INT8 (weights)", "model": label,
                     **latency(lambda: s8.run(None, feed), a.warmup, a.repeats),
                     "max_abs_logit_diff": float(np.abs(o8 - ref).max()), "size_MB": p8.stat().st_size / 1e6})
    except Exception as exc:          # recorded, not hidden
        rows.append({"runtime": "ONNX Runtime dynamic INT8 (weights)", "model": label, "error": str(exc)})
    for r in rows:
        print(f"{r['runtime']:40s} {r.get('mean_ms', float('nan')):8.1f} ms  max|Δlogit| {r.get('max_abs_logit_diff', float('nan')):.2e}"
              f"  {r.get('size_MB', 0):.1f} MB {r.get('error', '')}")
    return rows


def suite_preprocess(a):
    from .faces import FaceCropper, PreprocessConfig, extract_face_track, freq_features, jpeg_roundtrip
    # content-independent stage costs on a fixed array (always measured)
    x = np.random.default_rng(0).integers(0, 255, (a.frames, a.size, a.size, 3), dtype=np.uint8)
    rows = [{"stage": "jpeg_q95_roundtrip", "frames": a.frames, **latency(lambda: jpeg_roundtrip(x, 95), a.warmup, a.repeats)},
            {"stage": "freq_features_64", "frames": a.frames, **latency(lambda: freq_features(x), a.warmup, a.repeats)},
            {"stage": "freq_features_64+4", "frames": a.frames,
             **latency(lambda: freq_features(x, extras=True), a.warmup, a.repeats)}]
    for r in rows:
        print(f"{r['stage']:22s} {r['mean_ms']:.1f}±{r['std_ms']:.1f} ms per {a.frames}-frame video")
    if not a.video:
        print("decode/detect timing skipped (no --video)")
        return rows
    cfg = PreprocessConfig(num_frames=a.frames)
    cropper = FaceCropper(config=cfg)
    ts, tf, tr = [], [], None
    for _ in range(a.repeats_pre):
        t = time.perf_counter()
        tr = extract_face_track(a.video, cropper, cfg)
        ts.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        freq_features(jpeg_roundtrip(tr.faces))
        tf.append((time.perf_counter() - t) * 1000)
    row = {"video": Path(a.video).name, "detector": cropper.kind, "frames": a.frames,
           "decode_detect_crop_mean_ms": statistics.fmean(ts), "decode_detect_crop_std_ms": statistics.pstdev(ts),
           "jpeg_fft_mean_ms": statistics.fmean(tf), "face_ratio": tr.face_ratio, "repeats": a.repeats_pre}
    print(row)
    return rows + [row]


def suite_flow(a):
    """Cost of an optical-flow motion stream vs the feature-difference stream (EXP-OF1, feasibility).

    Flow needs CONSECUTIVE frames: T sampled positions -> T frame pairs at --size, i.e. T extra decoded
    frames per video. Measured: OpenCV DIS (3 presets) and Farneback on grey crops, torchvision RAFT-small
    (random weights: cost does not depend on weight values), and the feature-difference motion stream."""
    import cv2
    from torchvision.models.optical_flow import raft_small
    from .nets import motion_features
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (a.frames + 1, a.size, a.size), dtype=np.uint8)
    if a.strip:
        from .faces import load_strip
        g = load_strip(a.strip, a.size)
        base = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in g])
        base = np.concatenate([base, base[-1:]])
    rows = []
    for name, preset in (("DIS ultrafast", cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST),
                         ("DIS fast", cv2.DISOPTICAL_FLOW_PRESET_FAST), ("DIS medium", cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)):
        dis = cv2.DISOpticalFlow_create(preset)
        rows.append({"method": f"OpenCV {name}", "pairs": a.frames,
                     **latency(lambda dis=dis: [dis.calc(base[i], base[i + 1], None) for i in range(a.frames)], a.warmup, a.repeats)})
    rows.append({"method": "OpenCV Farneback", "pairs": a.frames,
                 **latency(lambda: [cv2.calcOpticalFlowFarneback(base[i], base[i + 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
                                    for i in range(a.frames)], a.warmup, a.repeats)})
    raft = raft_small(weights=None, progress=False).eval()
    x1 = torch.rand(a.frames, 3, a.size, a.size) * 2 - 1
    x2 = torch.rand(a.frames, 3, a.size, a.size) * 2 - 1
    for it in (12, 4):
        r = {"method": f"torchvision RAFT-small ({it} iterations)", "pairs": a.frames,
             "params_M": sum(p.numel() for p in raft.parameters()) / 1e6}
        r["gmacs_per_video"] = gmacs(lambda u, v, it=it: raft(u, v, num_flow_updates=it), x1, x2)
        r.update(latency(lambda it=it: raft(x1, x2, num_flow_updates=it), 1, max(3, a.repeats // 4)))
        rows.append(r)
    feats = torch.randn(1, a.frames, 1280)
    rows.append({"method": "feature-difference motion stream (cached B0 features)", "pairs": a.frames,
                 **latency(lambda: motion_features(feats, "signed", None), a.warmup, a.repeats)})
    for r in rows:
        print(f"{r['method']:55s} {r['mean_ms']:9.2f} ± {r['std_ms']:.2f} ms per {a.frames}-pair video"
              + (f"  {r['gmacs_per_video']:.1f} GMAC" if r.get("gmacs_per_video") else ""))
    return rows


def suite_checkpoints(a):
    """Interleaved latency of trained checkpoints (network only: backbone + head, batch 1, T frames).

    Each round times every checkpoint in a rotated order, so slow phases of a shared VM hit all
    models alike. Reported: per-round means, mean of round means, and p50/p95 over all runs."""
    from .inference import load_checkpoint
    models = []
    for path in a.checkpoints:
        m, ck, _ = load_checkpoint(path, torch.device("cpu"))
        m.eval()
        T, S, fd = int(ck.get("num_frames", a.frames)), int(ck.get("img_size", a.size)), int(ck.get("freq_dim", 64))
        x, f, mk = torch.rand(1, T, 3, S, S), torch.rand(1, T, fd), torch.ones(1, T, dtype=torch.bool)
        fn = (lambda m=m, x=x, f=f, mk=mk: m.head(m.features(x), f, mk)) if hasattr(m, "head") else (lambda m=m, x=x: m(x))
        models.append({"checkpoint": Path(path).name, "head": ck.get("head"), "backbone": ck.get("backbone"),
                       "params_M": sum(p.numel() for p in m.parameters()) / 1e6, "fn": fn, "runs": [], "rounds": []})
    for r in range(a.rounds):
        order = models[r % len(models):] + models[:r % len(models)]
        for mod in order:
            lat = latency(mod["fn"], a.warmup, a.repeats)
            mod["rounds"].append(lat["mean_ms"])
            mod["runs"].append(lat)
    out = []
    for mod in models:
        out.append({"checkpoint": mod["checkpoint"], "head": mod["head"], "backbone": mod["backbone"],
                    "params_M": mod["params_M"], "round_means_ms": mod["rounds"],
                    "mean_ms": statistics.fmean(mod["rounds"]), "sd_of_round_means_ms": statistics.pstdev(mod["rounds"]),
                    "p50_ms": statistics.median(r["p50_ms"] for r in mod["runs"]),
                    "p95_ms": max(r["p95_ms"] for r in mod["runs"]), "repeats_per_round": a.repeats})
        print(f"{mod['checkpoint'][:60]:60s} {out[-1]['mean_ms']:7.1f} ms (sd of rounds {out[-1]['sd_of_round_means_ms']:.1f})")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all", choices=["backbones", "models", "onnx", "preprocess", "checkpoints", "flow", "all"])
    ap.add_argument("--backbones", nargs="*", default=DEFAULT_BACKBONES)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--repeats-pre", type=int, default=5)
    ap.add_argument("--video")
    ap.add_argument("--strip", help="face strip jpg for --suite flow (default: random frames)")
    ap.add_argument("--checkpoint", help="benchmark ONNX parity on a trained checkpoint instead")
    ap.add_argument("--checkpoints", nargs="*", default=[], help="trained checkpoints for --suite checkpoints")
    ap.add_argument("--rounds", type=int, default=5, help="interleaved rounds for --suite checkpoints")
    ap.add_argument("--out", default="results/benchmarks")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    res = {"env": env_info(a.threads), "config": {k: v for k, v in vars(a).items()}}
    if a.suite in ("backbones", "all"):
        res["backbones"] = suite_backbones(a)
    if a.suite in ("models", "all"):
        res["models"] = suite_models(a)
    if a.suite in ("onnx", "all"):
        model = None
        if a.checkpoint:
            from .inference import load_checkpoint
            model = load_checkpoint(a.checkpoint, torch.device("cpu"))[0]
        res["onnx"] = suite_onnx(a, model)
    if a.suite in ("preprocess", "all"):
        res["preprocess"] = suite_preprocess(a)
    if a.suite == "flow":
        res["flow"] = suite_flow(a)
    if a.suite == "checkpoints":
        res["checkpoints"] = suite_checkpoints(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"bench_{a.suite}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}.json"
    p.write_text(json.dumps(res, indent=1, default=float))
    print("saved", p)
    return res


if __name__ == "__main__":
    main()
