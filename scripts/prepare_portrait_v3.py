"""Prepare a private, compression-matched v3 exercise from the original pinned pilot."""

import argparse, csv, sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.portrait_pilot import dataset, normalize


def prepare_pilot(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "veritas_manifest.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "dataset", "generator", "holdout"])
        for name, raw in dataset(source):
            split, label, stem = name.split("/")
            filename = f"{split}-{label}-{stem}.png"
            if not cv2.imwrite(str(dest / filename), normalize(raw)):
                raise OSError("Could not save matched pixels")
            writer.writerow(
                [
                    filename,
                    "camera" if label == "real" else "generated",
                    "HeadshotClassification",
                    "StyleGAN2" if label == "fake" else "",
                    int(split == "data_crossval"),
                ]
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "source", type=Path, help="Pinned checkout or new directory to fetch into"
    )
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    prepare_pilot(args.source, args.dest)
