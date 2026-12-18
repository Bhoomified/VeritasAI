"""End-to-end wiring test. Requires ImageNet B0 weights. Never reports detection quality."""

import sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.v3_train import train
from ml.v3_data import LABELS
from scripts.install_model_bundle import install


def run():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rng = np.random.default_rng(17)
        for label in LABELS:
            d = root / "images" / label
            d.mkdir(parents=True)
            for i in range(32):
                Image.fromarray(
                    rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
                ).save(d / f"{i}.png")
        train(root / "images", root, "smoke", epochs=2)
        try:
            install(root / "models", root / "Smoke_ONLY.zip")
        except ValueError as exc:
            if "Research only" not in str(exc):
                raise
        else:
            raise AssertionError("Installer accepted smoke artifact")
        assert not (root / "models/current").exists()
        print("Fixture run complete. Installation rejected as required.")


if __name__ == "__main__":
    run()
