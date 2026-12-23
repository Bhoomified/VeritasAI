"""Render diagnostic images from the owner's retained pixels. Nothing is persisted."""

import cv2
import numpy as np
import torch
from django.contrib.auth.decorators import login_required
from django.http import Http404, HttpResponse
from django.shortcuts import get_object_or_404
from django.views.decorators.http import require_GET
from ml.v3 import signal, views, tensors
from ml.v3_data import rgb
from .models import AnalysisRecord
from .multievidence import deployed


def heatmap(values, size):
    normalized = cv2.normalize(values, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    return cv2.applyColorMap(cv2.resize(normalized, size), cv2.COLORMAP_INFERNO)


@torch.inference_mode()
def render(image, ev, kind):
    h, w = image.shape[:2]
    scale = min(1.0, 800 / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    base = cv2.cvtColor(cv2.resize(image, size), cv2.COLOR_RGB2BGR)
    if kind == "faces":
        for x, y, c, d in ev["face_boxes"]:
            cv2.rectangle(
                base,
                (round(scale * x), round(scale * y)),
                (round(scale * (x + c)), round(scale * (y + d))),
                (40, 230, 245),
                2,
            )
        return base
    if kind == "patches":
        strength = np.zeros(base.shape[:2], np.float32)
        count = np.zeros_like(strength)
        for (x, y, c, d), value in zip(ev["patch_boxes"], ev["patch_strength"]):
            region = np.s_[
                round(scale * y) : round(scale * (y + d)),
                round(scale * x) : round(scale * (x + c)),
            ]
            strength[region] += value
            count[region] += 1
        heat = heatmap(strength / np.maximum(count, 1), size)
        heat[count == 0] = base[count == 0]
        return cv2.addWeighted(base, 0.4, heat, 0.6, 0)
    if kind in ("frequency", "residual"):
        gray = cv2.cvtColor(views(image)[0][0], cv2.COLOR_RGB2GRAY)
        _, _, fft, res = signal(gray)
        return heatmap(fft if kind == "frequency" else abs(res), (512, 512))
    if kind == "attribution":
        try:
            spec, heads, net = deployed()
        except Exception:
            raise Http404
        if spec["configuration_sha256"] != ev["configuration_sha256"]:
            raise Http404
        # Exact class activation map for the standardized whole-image linear head.
        x = tensors(views(image)[0][:1], next(net.parameters()).device)
        fmap = net.features(x)[0].cpu().numpy()
        head = heads["branches"]["whole"]
        idx = spec["labels"].index(ev["votes"]["whole"])
        weights = np.array(head["weights"]) / np.array(head["scale"])
        v = weights[idx] if len(weights) > 1 else weights[0] * (1 if idx else -1)
        cam = np.maximum(0, np.tensordot(v, fmap, axes=1))
        return cv2.addWeighted(base, 0.45, heatmap(cam, size), 0.55, 0)
    raise Http404


@login_required
@require_GET
def visualization(request, pk, kind):
    r = get_object_or_404(
        AnalysisRecord,
        owner=request.user,
        pk=pk,
        media_type="image",
        video_deleted_at__isnull=True,
    )
    ev = r.report.get("forensics", {})
    if not r.video or "configuration_sha256" not in ev:
        raise Http404
    try:
        pixels = render(rgb(r.video.path), ev, kind)
    except FileNotFoundError:
        raise Http404
    ok, encoded = cv2.imencode(".png", pixels)
    if not ok:
        raise Http404
    return HttpResponse(
        encoded.tobytes(),
        content_type="image/png",
        headers={"Cache-Control": "private, no-store"},
    )
