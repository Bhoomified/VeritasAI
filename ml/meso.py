"""Experimental PyTorch port of Afchar et al. Meso4_DF (Apache 2.0).
See docs/mesonet/NOTICE. Uses tracked crops, no video calibration or verdict.
"""

import hashlib
from io import BytesIO
from pathlib import Path
import urllib.request

REV = "2144d56a30e48cdcac1976ff13a1c5cdc86376c6"
URL = f"https://raw.githubusercontent.com/DariusAf/MesoNet/{REV}/weights/Meso4_DF.h5"
SHA = "036ed30d04ffd9c7506f825b97c86aa64915f5818931da96817b169aad790af5"


def verified(raw):
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Unexpected Meso4_DF checksum")
    return raw


def setup(path):
    """Explicit launcher action only. Inference never downloads assets."""
    path = Path(path)
    if path.exists():
        verified(path.read_bytes())
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with urllib.request.urlopen(URL, timeout=30) as response:
        raw = verified(response.read(200000))
    tmp = path.with_suffix(".part")
    tmp.write_bytes(raw)
    tmp.replace(path)


def load(path, device):
    import torch
    from torch import nn
    import h5py

    layers = []
    # The original Keras network uses H,W,C flatten order and real=1.
    with h5py.File(BytesIO(verified(Path(path).read_bytes())), "r") as src:

        def tensor(group, key):
            return torch.from_numpy(src[f"{group}/{group}/{key}:0"][:])

        with torch.no_grad():
            for i, (inputs, outputs, k, pool) in enumerate(
                ((3, 8, 3, 2), (8, 8, 5, 2), (8, 16, 5, 2), (16, 16, 5, 4)), 5
            ):
                conv = nn.Conv2d(inputs, outputs, k, padding=k // 2)
                conv.weight.copy_(tensor(f"conv2d_{i}", "kernel").permute(3, 2, 0, 1))
                conv.bias.copy_(tensor(f"conv2d_{i}", "bias"))
                bn = nn.BatchNorm2d(outputs, eps=1e-3)
                for dest, name in (
                    (bn.weight, "gamma"),
                    (bn.bias, "beta"),
                    (bn.running_mean, "moving_mean"),
                    (bn.running_var, "moving_variance"),
                ):
                    dest.copy_(tensor(f"batch_normalization_{i}", name))
                layers.extend([conv, nn.ReLU(), bn, nn.MaxPool2d(pool)])
            layers.extend([nn.Flatten()])
            for i in (3, 4):
                weights = tensor(f"dense_{i}", "kernel")
                if i == 3:
                    weights = (
                        weights.reshape(8, 8, 16, 16)
                        .permute(2, 0, 1, 3)
                        .reshape(1024, 16)
                    )
                head = nn.Linear(*weights.shape)
                head.weight.copy_(weights.T)
                head.bias.copy_(tensor(f"dense_{i}", "bias"))
                layers.append(head)
                if i == 3:
                    layers.append(nn.LeakyReLU(0.1))
    net = nn.Sequential(*layers).eval().to(device)
    with torch.inference_mode():
        if not torch.isfinite(net(torch.zeros(1, 3, 256, 256, device=device))).all():
            raise ValueError("Invalid Meso4 outputs")
    return (
        net,
        dict(
            format="meso4-df",
            model_version="Meso4_DF-" + REV[:8],
            backbone="Meso4",
            head="Frame scores",
            kind="screen",
            img_size=256,
            num_frames=16,
            preprocess=dict(detector="haar", margin=1.4),
        ),
        device,
    )
