"""Fast, low-cost frame sampling + face cropping for VeritasAI.

Pipeline: video -> uniform frame sampling -> face detection (YuNet, Haar fallback)
          -> IoU face association -> EMA box smoothing -> square crop (margin) -> 224x224 RGB
          -> per-frame usable-face mask + quality -> cached JPEG strip.

* YuNet (Wu, Peng & Yu, Machine Intelligence Research 2023) is a ~230 KB ONNX detector.
  If the verified model file is missing the Haar cascade bundled with OpenCV is used, and
  the detector actually used is RECORDED (`FaceTrack.detector`), never assumed.
* Detection runs on a down-scaled copy of the frame (cheap); the crop is taken from the
  full-resolution frame (keeps high-frequency evidence).
* Training (strips) and inference (`jpeg_roundtrip`) apply the same JPEG q95 encoding to
  real AND fake faces, so JPEG statistics cannot separate the classes.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import scipy.fft as sfft

YUNET_FILE = "face_detection_yunet_2023mar.onnx"
YUNET_URLS = [
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
]
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "weights"
PREPROCESS_VERSION = 2          # bump when the crop/strip algorithm changes


@dataclass(frozen=True)
class PreprocessConfig:
    """Everything that changes the pixels a model sees. Hashed into every cache key."""
    num_frames: int = 16
    size: int = 224
    margin: float = 1.3
    det_width: int = 480
    det_score: float = 0.6
    smooth: float = 0.6            # EMA factor for box smoothing (0 = off)
    min_face_px: int = 40          # faces smaller than this (full-res px) are not "usable"
    jpeg_quality: int = 95
    detector: str = "yunet"        # requested detector; the one actually used is recorded separately
    version: int = PREPROCESS_VERSION

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def download_yunet(target_dir=DEFAULT_MODEL_DIR):
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / YUNET_FILE
    if path.exists() and sha256_file(path) == YUNET_SHA256:
        return path
    for url in YUNET_URLS:
        try:
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            if sha256_file(tmp) == YUNET_SHA256:
                tmp.replace(path)
                return path
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
    raise RuntimeError("Could not download a YuNet model with the expected SHA-256; Haar fallback will be used.")


def _iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-6)


class DetectorUnavailable(RuntimeError):
    """Neither the verified YuNet model nor an OpenCV Haar cascade can be loaded."""


def detector_available(model_path=None) -> bool:
    path = Path(model_path) if model_path else DEFAULT_MODEL_DIR / YUNET_FILE
    return path.exists() or hasattr(cv2, "CascadeClassifier")


class FaceCropper:
    def __init__(self, size=224, margin=1.3, det_width=480, score=0.6, model_path=None, config=None):
        if config is not None:
            size, margin, det_width, score = config.size, config.margin, config.det_width, config.det_score
        self.size, self.margin, self.det_width = size, margin, det_width
        self.kind = "haar"
        path = Path(model_path) if model_path else DEFAULT_MODEL_DIR / YUNET_FILE
        if path.exists() and (config is None or config.detector == "yunet"):
            try:
                self.det = cv2.FaceDetectorYN.create(str(path), "", (320, 320), score, 0.3, 20)
                self.kind = "yunet"
            except Exception:
                pass
        if self.kind == "haar":
            # OpenCV >= 5 removed CascadeClassifier from the main module: no silent degradation
            if not hasattr(cv2, "CascadeClassifier"):
                raise DetectorUnavailable(
                    f"YuNet model not found at {path} and this OpenCV build ({cv2.__version__}) has no Haar "
                    "cascades. Run: python -c \"from ml.faces import download_yunet; download_yunet()\"")
            self.det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            if self.det.empty():
                raise DetectorUnavailable("No face detector available (YuNet missing and Haar failed to load).")

    def detect_scored(self, frame):
        """Return list of ((x, y, w, h), score) in full-resolution coordinates."""
        h, w = frame.shape[:2]
        s = min(1.0, self.det_width / w)
        small = cv2.resize(frame, (int(w * s), int(h * s))) if s < 1 else frame
        if self.kind == "yunet":
            self.det.setInputSize((small.shape[1], small.shape[0]))
            _, faces = self.det.detect(small)
            raw = [] if faces is None else [(f[:4], float(f[-1])) for f in faces]
        else:
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            raw = [(b, 1.0) for b in self.det.detectMultiScale(gray, 1.1, 5, minSize=(24, 24))]
        return [(tuple(float(v) / s for v in b), sc) for b, sc in raw]

    def detect(self, frame):
        return [b for b, _ in self.detect_scored(frame)]

    def crop(self, frame, box):
        """Square crop around the face with margin; reflect-pads at borders. Returns RGB uint8."""
        x, y, w, h = box
        cx, cy, side = x + w / 2, y + h / 2, max(w, h) * self.margin
        side = max(side, 2.0)
        x1, y1 = int(round(cx - side / 2)), int(round(cy - side / 2))
        x2, y2 = x1 + int(round(side)), y1 + int(round(side))
        H, W = frame.shape[:2]
        pad = max(0, -x1, -y1, x2 - W, y2 - H)
        if pad:
            frame = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_REFLECT)
            x1, y1, x2, y2 = x1 + pad, y1 + pad, x2 + pad, y2 + pad
        face = cv2.resize(frame[y1:y2, x1:x2], (self.size, self.size), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(face, cv2.COLOR_BGR2RGB)


@dataclass
class VideoInfo:
    total_frames: int
    fps: float
    width: int
    height: int

    @property
    def duration(self):
        return self.total_frames / self.fps if self.fps > 0 else 0.0


def probe_video(video_path) -> VideoInfo:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video_path}")
    info = VideoInfo(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS) or 0),
                     int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def read_frames(video_path, num_frames=16):
    """Uniformly sample frames. Uses grab() (no decode-to-BGR) between targets = fast."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise ValueError(f"no frames: {video_path}")
    targets = np.unique(np.linspace(0, total - 1, min(num_frames, total)).astype(int))
    frames, idx = [], []
    if total <= 900:                       # short clip: sequential grab is fastest
        want, i = set(targets.tolist()), 0
        while i <= targets[-1]:
            if not cap.grab():
                break
            if i in want:
                ok, f = cap.retrieve()
                if ok:
                    frames.append(f)
                    idx.append(i)
            i += 1
    else:                                  # long video: seek
        for t in targets:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
            ok, f = cap.read()
            if ok:
                frames.append(f)
                idx.append(int(t))
    cap.release()
    if not frames:
        raise ValueError(f"no readable frames: {video_path}")
    return frames, idx


def sharpness(face_rgb) -> float:
    """Variance of the Laplacian (focus measure) on the grey crop."""
    return float(cv2.Laplacian(cv2.cvtColor(face_rgb, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())


@dataclass
class FaceTrack:
    faces: np.ndarray                      # [T,S,S,3] uint8 RGB
    mask: np.ndarray                       # [T] bool – usable face detected in this frame
    frame_indices: list
    detector: str
    boxes: list = field(default_factory=list)
    scores: list = field(default_factory=list)
    sharpness: list = field(default_factory=list)
    face_px: list = field(default_factory=list)
    multi_face_frames: int = 0
    config_digest: str = ""

    @property
    def face_ratio(self) -> float:
        return float(self.mask.mean()) if len(self.mask) else 0.0

    def summary(self) -> dict:
        return {"detector": self.detector, "face_ratio": round(self.face_ratio, 4),
                "frames": len(self.mask), "usable_frames": int(self.mask.sum()),
                "multi_face_frames": int(self.multi_face_frames),
                "median_face_px": float(np.median(self.face_px)) if self.face_px else 0.0,
                "median_sharpness": float(np.median(self.sharpness)) if self.sharpness else 0.0,
                "frame_indices": list(map(int, self.frame_indices)), "mask": self.mask.astype(int).tolist(),
                "config_digest": self.config_digest}


def extract_face_track(video_path, cropper: FaceCropper, config: PreprocessConfig | None = None) -> FaceTrack:
    config = config or PreprocessConfig()
    frames, idx = read_frames(video_path, config.num_frames)
    raw_boxes, usable, scores, multi = [], [], [], 0
    prev, misses = None, 0
    for f in frames:
        cand = cropper.detect_scored(f)
        multi += int(len(cand) > 1)
        box, sc, reacquired = None, 0.0, False
        if cand:
            if prev is None or misses >= 3:     # (re)acquire: largest face
                box, sc = max(cand, key=lambda c: c[0][2] * c[0][3])
                reacquired = True
            else:                               # associate with the tracked face; never jump identities
                b, s = max(cand, key=lambda c: _iou(c[0], prev))
                if _iou(b, prev) > 0.1:
                    box, sc = b, s
        if box is not None:
            if prev is not None and not reacquired and config.smooth > 0:   # EMA smoothing of the box
                a = config.smooth
                box = tuple(a * p + (1 - a) * c for p, c in zip(prev, box))
            prev, misses = box, 0
        else:
            misses += 1
        raw_boxes.append(box)
        usable.append(box is not None and min(box[2], box[3]) >= config.min_face_px)
        scores.append(float(sc))
    found = [b for b in raw_boxes if b is not None]
    if not found:                          # no face at all: centre crop, mask all False
        h, w = frames[0].shape[:2]
        s = min(h, w) / cropper.margin
        boxes = [((w - s) / 2, (h - s) / 2, s, s)] * len(frames)
    else:                                  # hold last box forward, back-fill before first detection
        boxes, last = [], found[0]
        for b in raw_boxes:
            last = b if b is not None else last
            boxes.append(last)
    faces = np.stack([cropper.crop(f, b) for f, b in zip(frames, boxes)])
    mask = np.array(usable, dtype=bool)
    sharp = [sharpness(fc) for fc, m in zip(faces, mask) if m]
    px = [float(min(b[2], b[3])) for b, m in zip(boxes, mask) if m]
    if len(faces) < config.num_frames:     # very short clip: repeat last frame, mark as not usable
        k = config.num_frames - len(faces)
        faces = np.concatenate([faces, np.repeat(faces[-1:], k, 0)])
        mask = np.concatenate([mask, np.zeros(k, dtype=bool)])
        scores += [0.0] * k
    return FaceTrack(faces, mask, idx, cropper.kind, [tuple(map(float, b)) for b in boxes], scores, sharp, px,
                     multi, config.digest())


def faces_from_video(video_path, cropper, num_frames=16):
    """Backward-compatible wrapper: (faces [T,S,S,3], face_ratio, frame indices)."""
    tr = extract_face_track(video_path, cropper, PreprocessConfig(num_frames=num_frames, size=cropper.size,
                                                                  margin=cropper.margin))
    return tr.faces, tr.face_ratio, tr.frame_indices


def save_strip(faces, path, quality=95):
    """Store T faces as ONE horizontal JPEG strip (~10x smaller than .npy)."""
    ok = cv2.imwrite(str(path), cv2.cvtColor(np.concatenate(list(faces), axis=1), cv2.COLOR_RGB2BGR),
                     [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise OSError(f"could not write strip {path}")


def jpeg_roundtrip(faces, quality=95):
    """Inference must see the same JPEG-q95 statistics the model was trained on (strips are JPEG)."""
    bgr = cv2.cvtColor(np.concatenate(list(faces), axis=1), cv2.COLOR_RGB2BGR)
    dec = cv2.imdecode(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR)
    S = faces.shape[1]
    return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB).reshape(S, -1, S, 3).transpose(1, 0, 2, 3)


def load_strip(path, size=224):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.shape[0] != size or img.shape[1] % size:
        raise ValueError(f"strip {path} has shape {img.shape}, incompatible with size {size}")
    return img.reshape(size, -1, size, 3).transpose(1, 0, 2, 3)   # [T,S,S,3]


_RADIAL_CACHE: dict = {}


def _radial_index(S, bins):
    key = (S, bins)
    if key not in _RADIAL_CACHE:
        yy, xx = np.indices((S, S))
        r = np.hypot(yy - S / 2, xx - S / 2)
        rn = r / r.max()
        ri = np.minimum((rn * bins).astype(int), bins - 1).ravel()
        _RADIAL_CACHE[key] = (ri, np.bincount(ri, minlength=bins), rn.ravel())
    return _RADIAL_CACHE[key]


FREQ_EXTRA = 4


def freq_features(faces, bins=64, extras=False):
    """Frequency stream: azimuthally averaged log power spectrum per frame (z-normalised
    per frame, so global brightness/contrast cannot be exploited), optionally followed by
    4 band descriptors: high-frequency energy share, mid/low and high/mid energy ratios
    (log) and the spectral slope of the radial profile.
    Up-sampling and blending in face-swap/GAN pipelines leave spectral traces
    (Durall et al. 2020; Frank et al. 2020; Qian et al. 2020).
    Returns float32 [T, bins (+4)]."""
    T, S = faces.shape[0], faces.shape[1]
    gray = faces.astype(np.float32).mean(-1)
    gray -= gray.mean(axis=(1, 2), keepdims=True)
    # single-precision, multi-threaded FFT (BENCH-006: 2.3x faster than numpy's complex128 path,
    # max |difference| of the z-scored profile 6e-4)
    mag = np.abs(sfft.fftshift(sfft.fft2(gray, workers=-1), axes=(-2, -1)))
    spec = np.log1p(mag).reshape(T, -1)
    ri, counts, rn = _radial_index(S, bins)
    idx = (ri[None, :] + bins * np.arange(T)[:, None]).ravel()        # one bincount for all frames
    prof = np.bincount(idx, weights=spec.ravel(), minlength=T * bins).reshape(T, bins) / counts
    out = (prof - prof.mean(1, keepdims=True)) / (prof.std(1, keepdims=True) + 1e-6)
    if not extras:
        return out.astype(np.float32)
    flat = (mag.astype(np.float64) ** 2).reshape(T, -1)
    low = flat[:, rn < 0.25].sum(1) + 1e-6
    mid = flat[:, (rn >= 0.25) & (rn < 0.6)].sum(1) + 1e-6
    high = flat[:, rn >= 0.6].sum(1) + 1e-6
    x = np.log(np.arange(1, bins + 1))
    slope = np.polyfit(x, prof.T, 1)[0]
    ex = np.stack([high / (low + mid + high), np.log(mid / low), np.log(high / mid), slope], 1)
    return np.concatenate([out, ex], 1).astype(np.float32)
