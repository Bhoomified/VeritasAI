"""Production inference for VeritasAI (used by the Django orchestrator).

Works with checkpoints produced by ml.train_head (approaches A-frozen, B, C; format v2/v3)
and ml.finetune (approaches A, D).

Safety rules (no confident WRONG answers, no fabricated confidence)
  * no / invalid checkpoint                 -> MODEL_UNAVAILABLE  (never a REAL/FAKE)
  * unreadable / over-limit video            -> UNSUPPORTED_VIDEO
  * usable face in < MIN_FACE_RATIO of frames -> INSUFFICIENT_FACIAL_EVIDENCE
  * calibrated P(fake) within `band` of the validation threshold -> INCONCLUSIVE
  * otherwise LIKELY_MANIPULATED / LIKELY_AUTHENTIC
  A probability is labelled "calibrated" only when the checkpoint carries a temperature
  fitted on validation data (format v3); older checkpoints report an uncalibrated score.
"""
from __future__ import annotations

import logging
import os
import pickle
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .faces import (DEFAULT_MODEL_DIR, YUNET_FILE, DetectorUnavailable, FaceCropper, PreprocessConfig, extract_face_track,
                    freq_features, jpeg_roundtrip, probe_video)
from .nets import STREAMS, Backbone, FrameModel, VideoModel, build_any_head, build_head

log = logging.getLogger("veritasai.inference")
MIN_FACE_RATIO = float(os.getenv("MIN_FACE_RATIO", "0.5"))
UNCERTAIN_BAND = float(os.getenv("UNCERTAIN_BAND", "0.1"))
MAX_VIDEO_SECONDS = float(os.getenv("MAX_VIDEO_SECONDS", "600"))
MAX_VIDEO_PIXELS = int(os.getenv("MAX_VIDEO_PIXELS", str(3840 * 2160)))
SUPPORTED_FORMATS = ("veritas-v2", "veritas-v3")
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))


class InferenceError(Exception):
    """Raised for model-availability problems (kept for backward compatibility)."""


class ResultState(str, Enum):
    LIKELY_AUTHENTIC = "likely_authentic"
    LIKELY_MANIPULATED = "likely_manipulated"
    INCONCLUSIVE = "inconclusive"
    INSUFFICIENT_FACES = "insufficient_faces"
    UNSUPPORTED_VIDEO = "unsupported_video"
    MODEL_UNAVAILABLE = "model_unavailable"
    ANALYSIS_FAILED = "analysis_failed"

    @property
    def label(self):
        return {"likely_authentic": "Likely Authentic", "likely_manipulated": "Likely Manipulated",
                "inconclusive": "Inconclusive", "insufficient_faces": "Insufficient Facial Evidence",
                "unsupported_video": "Unsupported Video", "model_unavailable": "Model Unavailable",
                "analysis_failed": "Analysis Failed"}[self.value]


@dataclass
class AnalysisOutcome:
    state: ResultState
    message: str = ""
    probability_fake: float | None = None     # calibrated if `calibrated`, else raw sigmoid score
    calibrated: bool = False
    threshold: float | None = None
    band: float | None = None
    decision_margin: float | None = None      # |p - threshold|
    model_version: str = ""
    approach: str = ""
    detector: str = ""
    face: dict = field(default_factory=dict)
    streams: dict = field(default_factory=dict)          # aux stream scores (uncalibrated) + gates
    timeline: list = field(default_factory=list)          # per sampled frame
    timings_ms: dict = field(default_factory=dict)
    video: dict = field(default_factory=dict)
    device: str = "cpu"
    evaluation: dict = field(default_factory=dict)       # held-out metrics of the checkpoint (for explanations)

    calibration: dict = field(default_factory=dict)

    def to_dict(self):
        d = asdict(self)
        d["state"] = self.state.value
        d["state_label"] = self.state.label
        return d


def review_band(media, fitted):
    """An explicit experimental override leaves checkpoint calibration intact."""
    key = f"{media}_REVIEW_BAND"
    value = os.getenv(key, "").strip()
    if not value:
        return fitted
    width = float(value)
    if not 0 <= width <= 1:
        raise ValueError(f"{key} must be between 0 and 1")
    return width


def decide(p, threshold, band, face_ratio, min_face_ratio=MIN_FACE_RATIO) -> ResultState:
    """Pure decision policy (unit-tested)."""
    if face_ratio < min_face_ratio:
        return ResultState.INSUFFICIENT_FACES
    if not (0 <= p <= 1 and 0 <= threshold <= 1 and 0 <= band <= 1):
        raise ValueError("Invalid decision policy or score")
    if abs(p - threshold) < band:
        return ResultState.INCONCLUSIVE
    return ResultState.LIKELY_MANIPULATED if p >= threshold else ResultState.LIKELY_AUTHENTIC


def _device():
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


@lru_cache(maxsize=2)               # model is loaded once per process, not once per upload
def load_checkpoint(checkpoint_path, device=None):
    """Return (model, checkpoint_dict, device). Only weights_only loading: no pickle code execution."""
    if not checkpoint_path or not Path(checkpoint_path).is_file():
        raise InferenceError("MODEL NOT TRAINED / DEMO ONLY: no valid trained checkpoint is configured.")
    device = device or _device()
    try:
        if Path(checkpoint_path).suffix.lower()==".h5":
            from .meso import load
            try:
                return load(checkpoint_path, device)
            except ImportError as exc:
                raise InferenceError("Install h5py to use the experimental video model.") from exc
        ck = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(ck, dict) or ck.get("format") not in SUPPORTED_FORMATS:
            raise ValueError("not a VeritasAI checkpoint (train with ml.train_head or ml.finetune)")
        if not ck.get("metrics"):
            raise ValueError("checkpoint carries no evaluation metrics – refusing an unvalidated model")
        if ck.get("synthetic_fixture") and os.getenv("VERITAS_ALLOW_SYNTHETIC_CHECKPOINT") != "1":
            raise ValueError("checkpoint was trained on synthetic test fixtures – it is not a detector")
        if ck["kind"] not in {"head", "frame", "video"}:
            raise ValueError("Unknown video architecture")
        if ck["format"] == "veritas-v3":
            for split in ("val", "test"):
                if not 0 <= ck["metrics"][split]["roc_auc"] <= 1:
                    raise ValueError("Invalid evaluation")
            if not (0 < ck["threshold"] < 1 and 0 <= ck["abstain_band"] <= 1):
                raise ValueError("Invalid policy")
            cal = ck.get("calibration") or {}
            if ck.get("calibrated"):
                if cal.get("method") == "platt":
                    if not (0 < cal["a"] < float("inf") and abs(cal["b"]) < float("inf")):
                        raise ValueError("Invalid Platt calibration")
                elif cal.get("method") != "temperature" or not 0 < cal["temperature"] < float("inf"):
                    raise ValueError("Missing validation calibration")
                if cal["threshold"] != ck["threshold"] or cal["band"] != ck["abstain_band"]:
                    raise ValueError("Operating point differs from fitted calibration")
        bb = Backbone(ck["backbone"], pretrained=False)
        fd = ck.get("freq_dim", 64)
        if ck["kind"] == "head":
            bb.load_state_dict(ck["backbone_state"])
            kw = dict(ck.get("head_kwargs", {}))
            kw.setdefault("freq_dim", fd)
            head = build_any_head(ck["head"], bb.dim, **kw)
            head.load_state_dict(ck["head_state"])
            model = VideoModel(bb, head)
        else:
            model = FrameModel(bb, agg=ck.get("agg", "prob")) if ck["kind"] == "frame" else VideoModel(bb, build_head(ck["head"], bb.dim, freq_dim=fd))
            model.load_state_dict(ck["model_state"])
    except (OSError, EOFError, AttributeError, IndexError, RuntimeError, TypeError, ValueError, KeyError, pickle.UnpicklingError) as exc:
        raise InferenceError(f"Invalid trained checkpoint: {exc}") from exc
    model.to(device).eval()
    return model, ck, device


@lru_cache(maxsize=4)
def _cropper(size=224, margin=1.3, detector="yunet"):
    return FaceCropper(model_path=DEFAULT_MODEL_DIR / YUNET_FILE,
                       config=PreprocessConfig(size=size, margin=margin, detector=detector))


def checkpoint_card(ck) -> dict:
    """Public, non-sensitive summary of a checkpoint for the UI / model registry."""
    m = ck.get("metrics", {})
    test = m.get("test", {})
    return {"model_version": ck.get("model_version", ""), "backbone": ck.get("backbone"), "head": ck.get("head"),
            "kind": ck.get("kind"), "num_frames": ck.get("num_frames", 16), "format": ck.get("format"),
            "calibrated": ck.get("calibrated") is True and (ck.get("calibration") or {}).get("method") in ("platt", "temperature"),
            "calibration_method": (ck.get("calibration") or {}).get("method", "temperature" if "temperature" in ck else "none"), "threshold": ck.get("threshold"),
            "test_roc_auc": test.get("roc_auc", test.get("auc")),
            "cross": {k: v.get("roc_auc", v.get("auc")) for k, v in m.items() if k.startswith("cross")},
            "created_utc": ck.get("created_utc", "")}


def analyse_video(video_path, checkpoint_path=None, progress=None, min_face_ratio=MIN_FACE_RATIO) -> AnalysisOutcome:
    """Full video -> decision pipeline. `progress(stage:str)` is called at each REAL stage."""
    t0 = time.perf_counter()
    step = progress or (lambda s: None)
    timings = {}

    step("loading_model")
    try:
        model, ck, device = load_checkpoint(checkpoint_path)
    except InferenceError as exc:
        return AnalysisOutcome(ResultState.MODEL_UNAVAILABLE, str(exc))
    timings["model_load_ms"] = (time.perf_counter() - t0) * 1000
    version = ck.get("model_version", "veritas")
    test = (ck.get("metrics") or {}).get("test") or {}
    evaluation = {"test_roc_auc": test.get("roc_auc"), "test_n": test.get("n"),
                  "dataset": Path(str(ck.get("feature_cache", ""))).name.split("_")[0]}
    base = dict(model_version=version, approach=ck.get("head", ck.get("kind", "")), device=str(device),
                evaluation=evaluation)

    step("validating_video")
    t = time.perf_counter()
    try:
        info = probe_video(video_path)
    except ValueError as exc:
        return AnalysisOutcome(ResultState.UNSUPPORTED_VIDEO, str(exc), **base)
    vinfo = {"frames": info.total_frames, "fps": round(info.fps, 3), "width": info.width, "height": info.height,
             "duration_s": round(info.duration, 2)}
    if info.total_frames <= 0 or info.width <= 0:
        return AnalysisOutcome(ResultState.UNSUPPORTED_VIDEO, "The video contains no decodable frames.", video=vinfo, **base)
    if info.duration > MAX_VIDEO_SECONDS:
        return AnalysisOutcome(ResultState.UNSUPPORTED_VIDEO,
                               f"Video is {info.duration:.0f}s long; the limit is {MAX_VIDEO_SECONDS:.0f}s.", video=vinfo, **base)
    if info.width * info.height > MAX_VIDEO_PIXELS:
        return AnalysisOutcome(ResultState.UNSUPPORTED_VIDEO, f"Resolution {info.width}x{info.height} exceeds the limit.",
                               video=vinfo, **base)
    timings["probe_ms"] = (time.perf_counter() - t) * 1000

    step("extracting_faces")
    t = time.perf_counter()
    pre = ck.get("preprocess") or {}
    cfg_d = (pre.get("preprocess") if isinstance(pre, dict) and "preprocess" in pre else pre) or {}
    T = int(ck.get("num_frames", 16))
    cfg = PreprocessConfig(detector=cfg_d.get("detector", "yunet"), num_frames=T, size=int(ck.get("img_size", 224)), margin=float(cfg_d.get("margin", 1.3)))
    try:
        track = extract_face_track(video_path, _cropper(cfg.size, cfg.margin, cfg.detector), cfg)
    except DetectorUnavailable as exc:
        log.error("face detector unavailable: %s", exc)
        return AnalysisOutcome(ResultState.MODEL_UNAVAILABLE,
                               "The face detector is not installed on this server, so no analysis can be made.",
                               video=vinfo, **base)
    except ValueError as exc:
        return AnalysisOutcome(ResultState.UNSUPPORTED_VIDEO, str(exc), video=vinfo, **base)
    timings["face_extraction_ms"] = (time.perf_counter() - t) * 1000
    if cfg_d.get("detector") and track.detector != cfg.detector:
        return AnalysisOutcome(ResultState.MODEL_UNAVAILABLE, "Required face detector unavailable.", **base)
    face = track.summary()
    timeline = [{"frame_index": int(i), "face": bool(m)} for i, m in zip(track.frame_indices, track.mask)]
    if track.face_ratio < min_face_ratio:
        timings["total_ms"] = (time.perf_counter() - t0) * 1000
        return AnalysisOutcome(ResultState.INSUFFICIENT_FACES,
                               f"A usable face was found in {track.face_ratio:.0%} of sampled frames "
                               f"(minimum {min_face_ratio:.0%}). VeritasAI only analyses videos with a clearly visible face.",
                               detector=track.detector, face=face, timeline=timeline, timings_ms=timings, video=vinfo, **base)

    step("running_model")
    t = time.perf_counter()
    if ck["format"] == "meso4-df":
        # Skip absent faces and padded samples. A frame score cannot calibrate a clip.
        with torch.inference_mode():
            x = torch.from_numpy(track.faces[track.mask]).permute(0,3,1,2).float().div_(255)
            scores = torch.sigmoid(-model(x.to(device))).flatten().cpu().tolist()
        if not scores or not np.isfinite(scores).all():
            return AnalysisOutcome(ResultState.ANALYSIS_FAILED, "No usable scores.", **base)
        for row,score in zip((r for r in timeline if r["face"]),scores):
            row["frame_score"] = round(score,6)
        evaluation["frame_screen"] = {"mean":float(np.mean(scores)), "samples":len(scores)}
        timings["model_ms"]=(time.perf_counter()-t)*1000
        timings["total_ms"]=(time.perf_counter()-t0)*1000
        return AnalysisOutcome(ResultState.INCONCLUSIVE,
            "Experimental facial deepfake screen. No calibrated clip decision is available. Review the sampled faces.",
            detector=track.detector, face=face,timeline=timeline,timings_ms=timings,video=vinfo,**base)
    faces = np.ascontiguousarray(jpeg_roundtrip(track.faces, cfg.jpeg_quality))     # identical to training strips
    x = torch.from_numpy(faces).permute(0, 3, 1, 2).unsqueeze(0).float().div_(255).to(device)
    f = torch.from_numpy(freq_features(faces, extras=bool(ck.get("freq_extras", False)))).unsqueeze(0).to(device)
    mask = torch.from_numpy(track.mask[:T]).unsqueeze(0).to(device)
    streams = {}
    with torch.inference_mode():
        if isinstance(model, VideoModel):
            feats = model.features(x)
            logit, extra = model.head(feats, f, mask)
            if "gates" in extra:
                streams["gates"] = dict(zip(STREAMS, map(float, extra["gates"][0].tolist())))
                streams["stream_scores"] = dict(zip(STREAMS, map(float, torch.sigmoid(extra["stream_logits"][0]).tolist())))
                streams["note"] = ("Gate weights show how the fusion layer weighted each evidence stream for this video; "
                                   "stream scores come from auxiliary per-stream classifiers and are not calibrated. "
                                   "Neither is a causal explanation.")
            if "frame_weights" in extra:
                for row, w in zip(timeline, extra["frame_weights"][0].tolist()):
                    row["attention"] = float(w)
            if "frame_logits" in extra:
                for row, z in zip(timeline, torch.sigmoid(extra["frame_logits"][0]).tolist()):
                    row["frame_score"] = float(z)
        else:
            logit = model(x)
        z = float(logit.reshape(-1)[0])
    timings["model_ms"] = (time.perf_counter() - t) * 1000

    step("calibrating")
    calib = ck.get("calibration") or ({"method": "temperature", "temperature": ck["temperature"]} if "temperature" in ck else {})
    calibrated = checkpoint_card(ck)["calibrated"]
    from .evaluation import apply_calibration
    p = float(apply_calibration([z], calib)[0])
    thr = float(ck.get("threshold", 0.5))
    band = float(ck.get("abstain_band", UNCERTAIN_BAND))
    band = review_band("VIDEO", band)
    state = decide(p, thr, band, track.face_ratio, min_face_ratio)
    timings["total_ms"] = (time.perf_counter() - t0) * 1000
    msg = {ResultState.INCONCLUSIVE: "The model score lies too close to the decision threshold to support a conclusion.",
           ResultState.LIKELY_MANIPULATED: "The detector found evidence consistent with facial manipulation.",
           ResultState.LIKELY_AUTHENTIC: "The detector found no evidence of facial manipulation above its threshold."}[state]
    if face["multi_face_frames"]:
        msg += f" Note: multiple faces appeared in {face['multi_face_frames']} sampled frames; only the tracked face was analysed."
    return AnalysisOutcome(state, msg, round(p, 6), calibrated, thr, band, round(abs(p - thr), 6), detector=track.detector,
                           calibration=calib, face=face, streams=streams, timeline=timeline, timings_ms=timings, video=vinfo, **base)


# ---------------------------------------------------------------- backward-compatible API
@dataclass
class PredictionResult:
    prediction: str
    confidence: float
    frame_count: int
    model_version: str
    device: str
    probability_fake: float = 0.0
    low_confidence: bool = False
    face_ratio: float = 0.0
    stream_weights: dict = None
    seconds: float = 0.0


def predict_video(video_path, checkpoint_path=None, num_frames=None, use_imagenet_weights=False):
    """Phase-1 compatible wrapper. Raises InferenceError for every non-decision outcome."""
    out = analyse_video(video_path, checkpoint_path)
    if out.state not in (ResultState.LIKELY_AUTHENTIC, ResultState.LIKELY_MANIPULATED, ResultState.INCONCLUSIVE):
        raise InferenceError(out.message)
    fake = out.probability_fake >= out.threshold
    return PredictionResult("FAKE" if fake else "REAL", out.probability_fake if fake else 1 - out.probability_fake,
                            len(out.timeline), out.model_version, out.device, out.probability_fake,
                            out.state == ResultState.INCONCLUSIVE, out.face.get("face_ratio", 0.0),
                            out.streams.get("gates"), out.timings_ms.get("total_ms", 0) / 1000)
