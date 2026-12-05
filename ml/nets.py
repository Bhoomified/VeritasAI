"""Backbones (frame encoders) and temporal heads for VeritasAI.

Tensor conventions (B = videos, T = frames, D = backbone feature dim, F = frequency dim):
    frames  [B, T, 3, 224, 224] float in 0..1 (normalisation happens inside `Backbone`)
    rgb     [B, T, D]   cached backbone features
    freq    [B, T, F]   per-frame frequency descriptors (see ml.faces.freq_features)
    mask    [B, T]      bool, True where a usable face was detected (optional)
Every head returns (logit [B], extra: dict).
"""
import math
import os

import torch
import torchvision.models as tvm
from torch import nn

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

#            name                : (builder,              weights enum name)
BACKBONES = {
    "mobilenet_v3_small": (tvm.mobilenet_v3_small, "MobileNet_V3_Small_Weights"),
    "mobilenet_v3_large": (tvm.mobilenet_v3_large, "MobileNet_V3_Large_Weights"),
    "shufflenet_v2_x1_0": (tvm.shufflenet_v2_x1_0, "ShuffleNet_V2_X1_0_Weights"),
    "efficientnet_b0":    (tvm.efficientnet_b0,    "EfficientNet_B0_Weights"),
    "efficientnet_b2":    (tvm.efficientnet_b2,    "EfficientNet_B2_Weights"),
    "efficientnet_b4":    (tvm.efficientnet_b4,    "EfficientNet_B4_Weights"),
    "regnet_y_800mf":     (tvm.regnet_y_800mf,     "RegNet_Y_800MF_Weights"),
    "convnext_tiny":      (tvm.convnext_tiny,      "ConvNeXt_Tiny_Weights"),
    "resnext50_32x4d":    (tvm.resnext50_32x4d,    "ResNeXt50_32X4D_Weights"),  # original repo baseline
}
STREAMS = ("appearance", "motion", "frequency")


class Backbone(nn.Module):
    """float image batch [B,3,H,W] in 0..1 -> feature vector [B,D]. Normalisation is inside
    the module so exported ONNX models need no extra preprocessing code."""

    def __init__(self, name="efficientnet_b0", pretrained=True):
        super().__init__()
        if name not in BACKBONES:
            raise ValueError(f"unknown backbone {name!r}; choose from {sorted(BACKBONES)}")
        builder, wname = BACKBONES[name]
        weights = getattr(tvm, wname).DEFAULT if pretrained and not os.getenv("VERITAS_OFFLINE") else None
        m = builder(weights=weights)
        if hasattr(m, "fc"):
            m.fc = nn.Identity()
        elif name.startswith("convnext"):
            m.classifier[2] = nn.Identity()
        else:
            m.classifier = nn.Identity()
        self.net, self.name, self.pretrained = m, name, weights is not None
        self.register_buffer("mean", MEAN.clone(), persistent=False)
        self.register_buffer("std", STD.clone(), persistent=False)
        m.eval()
        with torch.no_grad():
            self.dim = self.net(torch.zeros(1, 3, 64, 64)).shape[1]
        m.train()

    def forward(self, x):
        return self.net((x - self.mean) / self.std)

    def blocks(self):
        """Ordered list of top-level stages (used for partial unfreezing)."""
        n = self.net
        if hasattr(n, "features"):
            return list(n.features)
        if hasattr(n, "trunk_output"):
            return [n.stem] + list(n.trunk_output)
        if hasattr(n, "stage2"):  # ShuffleNetV2
            return [n.conv1, n.stage2, n.stage3, n.stage4, n.conv5]
        return [nn.Sequential(n.conv1, n.bn1), n.layer1, n.layer2, n.layer3, n.layer4]

    def freeze(self, trainable_last=0):
        for p in self.parameters():
            p.requires_grad = False
        if trainable_last:
            for b in self.blocks()[-trainable_last:]:
                for p in b.parameters():
                    p.requires_grad = True


# ----------------------------------------------------------------- temporal heads
def _masked_mean_std(h, mask):
    if mask is None:
        return h.mean(1), h.std(1, unbiased=False)
    m = mask.unsqueeze(-1).float()
    n = m.sum(1).clamp_min(1.0)
    mu = (h * m).sum(1) / n
    var = (((h - mu.unsqueeze(1)) ** 2) * m).sum(1) / n
    return mu, var.clamp_min(0).sqrt()


class AttnPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Linear(d, 1)

    def forward(self, x, mask=None):                    # x [B,T,d]
        s = self.score(x).squeeze(-1)
        if mask is not None:
            # never mask every frame of a video (would give NaN); fall back to uniform
            safe = mask | (~mask.any(1, keepdim=True))
            s = s.masked_fill(~safe, -1e4)
        w = torch.softmax(s, 1)                         # [B,T]
        return (w.unsqueeze(-1) * x).sum(1), w


class SeqEncoder(nn.Module):
    """Projects per-frame features and models time. kind in mean|max|lstm|gru|tcn|attn."""
    KINDS = ("mean", "max", "lstm", "gru", "tcn", "attn")

    def __init__(self, in_dim, kind="gru", hid=128, drop=0.3):
        super().__init__()
        if kind not in self.KINDS:
            raise ValueError(f"unknown temporal model {kind!r}")
        self.kind = kind
        self.proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Dropout(drop), nn.Linear(in_dim, hid), nn.GELU())
        if kind in ("lstm", "gru"):
            rnn = nn.LSTM if kind == "lstm" else nn.GRU
            self.rnn = rnn(hid, hid // 2, batch_first=True, bidirectional=True)
        elif kind == "tcn":
            self.tcn = nn.Sequential(nn.Conv1d(hid, hid, 3, padding=1), nn.GELU(),
                                     nn.Conv1d(hid, hid, 3, padding=2, dilation=2), nn.GELU())
        elif kind == "attn":
            self.tf = nn.TransformerEncoderLayer(hid, 4, hid * 2, 0.1, batch_first=True, norm_first=True)
        self.pool = AttnPool(hid)
        self.out_dim = hid * 2 if kind == "mean" else hid

    def forward(self, x, mask=None):
        h = self.proj(x)
        if self.kind == "mean":
            mu, sd = _masked_mean_std(h, mask)
            return torch.cat([mu, sd], -1), None
        if self.kind == "max":
            if mask is not None:
                h = h.masked_fill(~(mask | ~mask.any(1, keepdim=True)).unsqueeze(-1), -1e4)
            return h.max(1).values, None
        if self.kind in ("lstm", "gru"):
            h, _ = self.rnn(h)
        elif self.kind == "tcn":
            h = h + self.tcn(h.transpose(1, 2)).transpose(1, 2)
        elif self.kind == "attn":
            h = self.tf(h)
        return self.pool(h, mask)


class TemporalHead(nn.Module):
    """Approach B / D head: RGB feature sequence -> logit."""

    def __init__(self, in_dim, kind="gru", hid=128, drop=0.3, **_):
        super().__init__()
        self.enc = SeqEncoder(in_dim, kind, hid, drop)
        self.cls = nn.Sequential(nn.Dropout(drop), nn.Linear(self.enc.out_dim, 1))

    def forward(self, rgb, freq=None, mask=None):
        z, w = self.enc(rgb, mask)
        extra = {} if w is None else {"frame_weights": w}
        return self.cls(z).squeeze(-1), extra


def motion_features(rgb, mode="signed", mask=None):
    """Temporal feature differences (an inexpensive temporal cue, NOT optical flow).

    signed : d_t = f_t - f_{t-1}
    abs    : |d_t|
    both   : [d_t, |d_t|]  (doubles the input dim)
    d_0 = 0. Differences touching a frame without a usable face are zeroed.
    """
    d = torch.cat([torch.zeros_like(rgb[:, :1]), rgb[:, 1:] - rgb[:, :-1]], 1)
    if mask is not None:
        valid = mask.clone()
        valid[:, 1:] = mask[:, 1:] & mask[:, :-1]
        valid[:, 0] = False
        d = d * valid.unsqueeze(-1).float()
    if mode == "abs":
        return d.abs()
    if mode == "both":
        return torch.cat([d, d.abs()], -1)
    return d


class FusionHead(nn.Module):
    """Approach C – VeritasAI tri-stream detector on top of ONE shared frozen CNN.

    stream 1  appearance : backbone features f_t
    stream 2  motion     : feature differences f_t - f_{t-1} (cheap temporal-inconsistency cue)
    stream 3  frequency  : FFT radial log-power profile (+ band ratios) per face crop

    fusion modes
        concat  : [z_a, z_m, z_f] -> linear            (no explicit weights)
        equal   : (z_a + z_m + z_f) / 3                 (fixed equal weights)
        learned : softmax(w) global scalar weights      (one weight per stream, shared by all videos)
        gated   : softmax(g([z_a,z_m,z_f])) per video   (adaptive, input-dependent)
    Modality dropout randomly hides one stream per training sample; auxiliary per-stream
    classifiers keep every stream predictive on its own (counteracts modality dominance;
    cf. OGM-GE, Peng et al. CVPR 2022, and alternating optimisation in AMONet, Xing et al. 2026).
    """
    FUSIONS = ("concat", "equal", "learned", "gated")

    def __init__(self, in_dim, freq_dim=64, kind="gru", hid=128, drop=0.3, mod_drop=0.2, streams="amf",
                 fusion="gated", motion="signed", freq_kind="tcn", **_):
        super().__init__()
        if fusion not in self.FUSIONS:
            raise ValueError(f"unknown fusion {fusion!r}")
        self.active = [c in streams for c in "amf"]        # a=appearance m=motion f=frequency (ablations)
        if not any(self.active):
            raise ValueError("at least one stream must be active")
        self.fusion, self.motion, self.mod_drop = fusion, motion, mod_drop
        mdim = in_dim * 2 if motion == "both" else in_dim
        self.encs = nn.ModuleList([SeqEncoder(in_dim, kind, hid, drop),
                                   SeqEncoder(mdim, kind, hid, drop),
                                   SeqEncoder(freq_dim, freq_kind, hid // 2, drop)])
        dims = [e.out_dim for e in self.encs]
        self.align = nn.ModuleList([nn.Linear(d, hid) for d in dims])
        self.gate = nn.Sequential(nn.Linear(hid * 3, hid), nn.GELU(), nn.Linear(hid, 3))
        self.static_w = nn.Parameter(torch.zeros(3))
        self.aux = nn.ModuleList([nn.Linear(hid, 1) for _ in dims])
        self.cls = nn.Sequential(nn.Dropout(drop), nn.Linear(hid * 3 if fusion == "concat" else hid, 1))

    def _drop_mask(self, B, device):
        """bool [B,3]: streams hidden for this sample (training only)."""
        off = torch.tensor([not a for a in self.active], device=device).expand(B, 3)
        if not (self.training and self.mod_drop > 0 and sum(self.active) > 1):
            return off.clone()
        drop = torch.rand(B, device=device) < self.mod_drop
        which = torch.randint(0, 3, (B,), device=device)
        m = torch.zeros(B, 3, dtype=torch.bool, device=device)
        m[drop, which[drop]] = True
        m = m | off
        m[m.all(1)] = off[m.all(1)]                         # never hide every active stream
        return m

    def forward(self, rgb, freq, mask=None):
        inputs = (rgb, motion_features(rgb, self.motion, mask), freq)
        zs = [a(e(x, mask)[0]) for a, e, x in zip(self.align, self.encs, inputs)]
        z = torch.stack(zs, 1)                                   # [B,3,hid]
        hidden = self._drop_mask(z.shape[0], z.device)            # [B,3]
        if self.fusion == "gated":
            g = self.gate(z.flatten(1))
        else:
            g = self.static_w.expand(z.shape[0], 3)
            if self.fusion in ("equal", "concat"):
                g = torch.zeros_like(g)
        w = torch.softmax(g.masked_fill(hidden, -1e4), 1)        # [B,3]
        if self.fusion == "concat":
            fused = (z * (~hidden).unsqueeze(-1).float()).flatten(1)
        else:
            fused = (w.unsqueeze(-1) * z).sum(1)
        aux = torch.cat([h(zi) for h, zi in zip(self.aux, zs)], -1)          # [B,3]
        ent = -(w * (w.clamp_min(1e-9)).log()).sum(1) / math.log(max(2, sum(self.active)))
        return self.cls(fused).squeeze(-1), {
            "aux": aux[:, [i for i, a in enumerate(self.active) if a]],     # [B,#active]
            "stream_logits": aux, "gates": w, "gate_entropy": ent,
        }


def build_head(name, in_dim, **kw):
    if name == "fusion":
        return FusionHead(in_dim, **kw)
    return TemporalHead(in_dim, kind=name, **kw)


class VideoModel(nn.Module):
    """Backbone + head in one module (used for fine-tuning, inference and ONNX export)."""

    def __init__(self, backbone, head):
        super().__init__()
        self.backbone, self.head = backbone, head

    def features(self, frames):
        B, T = frames.shape[:2]
        return self.backbone(frames.flatten(0, 1)).view(B, T, -1)

    def forward(self, frames, freq=None, mask=None):              # frames [B,T,3,H,W] 0..1
        return self.head(self.features(frames), freq, mask)[0]


class FrameModel(nn.Module):
    """Approach A: per-frame classifier; video score = aggregation of frame scores.
    agg = 'prob' (mean probability, original) or 'logit' (mean logit)."""

    def __init__(self, backbone, drop=0.3, agg="prob"):
        super().__init__()
        self.backbone, self.agg = backbone, agg
        self.cls = nn.Sequential(nn.Dropout(drop), nn.Linear(backbone.dim, 1))

    def forward_frames(self, x):                                 # [N,3,H,W]
        return self.cls(self.backbone(x)).squeeze(-1)

    def forward(self, frames, freq=None, mask=None):             # [B,T,3,H,W] -> video logit
        B, T = frames.shape[:2]
        z = self.forward_frames(frames.flatten(0, 1)).view(B, T)
        return aggregate_frame_logits(z, self.agg, mask)


class FrameHead(nn.Module):
    """Approach A on CACHED features (frozen backbone): linear frame classifier + aggregation."""

    def __init__(self, in_dim, drop=0.3, agg="prob", **_):
        super().__init__()
        self.agg = agg
        self.cls = nn.Sequential(nn.LayerNorm(in_dim), nn.Dropout(drop), nn.Linear(in_dim, 1))

    def frame_logits(self, rgb):
        return self.cls(rgb).squeeze(-1)                         # [B,T]

    def forward(self, rgb, freq=None, mask=None):
        z = self.frame_logits(rgb)
        return aggregate_frame_logits(z, self.agg, mask), {"frame_logits": z}


def aggregate_frame_logits(z, agg="prob", mask=None):
    m = torch.ones_like(z, dtype=torch.bool) if mask is None else (mask | ~mask.any(1, keepdim=True))
    mf = m.float()
    if agg == "logit":
        return (z * mf).sum(1) / mf.sum(1).clamp_min(1)
    if agg == "max":
        return z.masked_fill(~m, -1e4).max(1).values
    p = (torch.sigmoid(z) * mf).sum(1) / mf.sum(1).clamp_min(1)
    return torch.logit(p.clamp(1e-6, 1 - 1e-6))


def build_any_head(name, in_dim, **kw):
    """Factory covering approach A (frame_*) as well as B/C heads."""
    if name.startswith("frame"):
        agg = name.split("_", 1)[1] if "_" in name else "prob"
        return FrameHead(in_dim, agg=agg, **{k: v for k, v in kw.items() if k == "drop"})
    return build_head(name, in_dim, **kw)


def count_params(m, trainable=False):
    return sum(p.numel() for p in m.parameters() if (p.requires_grad or not trainable))
