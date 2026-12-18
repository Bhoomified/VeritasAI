"""Single-face spatial classification. No temporal padding or video checkpoints."""
import math
from pathlib import Path

import cv2
import torch
from torch import nn

from .evaluation import apply_calibration
from .faces import FaceCropper, PreprocessConfig
from .inference import AnalysisOutcome, ResultState, decide, review_band
from .nets import Backbone


def face_tensor(path, cropper):
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Unreadable image")
    boxes = [box for box in cropper.detect(frame) if min(box[2:]) >= 32]
    if not boxes:
        return None
    rgb = cropper.crop(frame, max(boxes, key=lambda b: b[2] * b[3]))
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div(255)


def load_image_model(path):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    cal = ck["calibration"]
    if not (ck["format"] == "veritas-image-v1" and ck["synthetic_fixture"] is False
            and ck["model_version"] and ck["detector"] in ("haar", "yunet")
            and ck["split_digest"] and ck["epochs"] > 0
            and 0 <= ck["metrics"]["test"]["roc_auc"] <= 1
            and 0 <= ck["metrics"]["val"]["roc_auc"] <= 1
            and cal["method"] == "platt" and cal["split"] == "val"
            and math.isfinite(cal["a"]) and cal["a"] > 0 and math.isfinite(cal["b"])
            and 0 < cal["threshold"] < 1 and 0 <= cal["band"] <= 1):
        raise ValueError("Invalid image checkpoint")
    bb = Backbone("efficientnet_b0", pretrained=False)
    model = nn.Sequential(bb, nn.Linear(bb.dim, 1))
    model.load_state_dict(ck["model_state"])
    return model.eval(), ck


def image_cropper(ck):
    cropper = FaceCropper(config=PreprocessConfig(detector=ck["detector"]))
    if cropper.kind != ck["detector"]:
        raise ValueError("Required face detector unavailable")
    return cropper


@torch.inference_mode()
def analyse_image(path, checkpoint, progress):
    progress("loading_model")
    unavailable = AnalysisOutcome(ResultState.MODEL_UNAVAILABLE, "A validated image detector is unavailable.")
    if not checkpoint or not Path(checkpoint).is_file():
        return unavailable
    try:
        model, ck = load_image_model(checkpoint)
        cropper = image_cropper(ck)
    except Exception:
        return unavailable
    progress("extracting_faces")
    x = face_tensor(path, cropper)
    base = dict(model_version=ck["model_version"], detector=cropper.kind, approach="Spatial CNN")
    if x is None:
        return AnalysisOutcome(ResultState.INSUFFICIENT_FACES, "No suitable face in this image.", **base)
    progress("running_model")
    z = model(x.unsqueeze(0)).item()
    if not math.isfinite(z):
        return unavailable
    progress("calibrating")
    cal = ck["calibration"]
    p = float(apply_calibration([z], cal)[0])
    t, b = cal["threshold"], review_band("IMAGE", cal["band"])
    return AnalysisOutcome(decide(p, t, b, 1), "Only the largest detected face was analysed.",
                           p, True, t, b, abs(p-t), calibration=cal, **base)
