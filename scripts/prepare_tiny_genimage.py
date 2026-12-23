"""Stream a private pilot from TheKernel01/Tiny-GenImage into VeritasAI.

Use only where the source terms allow. Sampling is first eligible per group,
not a representative benchmark. No upstream Python code is executed.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import ImageOps

SOURCE = "TheKernel01/Tiny-GenImage"
# Numeric fallback per github.com/sharlenetissue/AIGC_dataset_builder
NAMES = [
    "Real",
    "ADM",
    "BigGAN",
    "GLIDE",
    "Midjourney",
    "SD14",
    "SD15",
    "VQDM",
    "Wukong",
]


def decode(value, names):
    if isinstance(value, int):
        if not 0 <= value < len(names):
            raise ValueError("Unexpected dataset ID")
        value = names[value]
    return "".join(c for c in str(value).lower() if c.isalnum())


def prepare(stream, dest, n, revision, limit, third="SD14"):
    if dest.exists() or n < 1:
        raise ValueError("Choose a new output folder and positive sample size")
    features = getattr(stream, "features", None) or {}
    generators = getattr(features.get("generator"), "names", None) or NAMES
    labels = getattr(features.get("label"), "names", None) or ["real", "fake"]
    print("Generator mapping", generators, "Labels", labels)
    groups = {
        "real": "Real",
        "nature": "Real",
        "biggan": "BigGAN",
        "midjourney": "Midjourney",
        "sd14": "SD14",
        "stablediffusion14": "SD14",
        "stablediffusionv14": "SD14",
    }
    if third != "SD14":
        groups = {k: v for k, v in groups.items() if v != "SD14"}
        groups[third.lower()] = third
    print("Requested families: Real, BigGAN, Midjourney,", third)
    counts = Counter()
    observed = Counter()
    seen = set()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / "subset"
        for i, row in enumerate(stream, 1):
            key = decode(row["generator"], generators)
            observed[key] += 1
            family = groups.get(key)
            if family and counts[family] < (3 * n if family == "Real" else n):
                real = family == "Real"
                expected = (
                    {"real", "nature", "natural", "camera"}
                    if real
                    else {"fake", "ai", "generated", "synthetic"}
                )
                if decode(row["label"], labels) not in expected:
                    raise ValueError(
                        "Generator and label disagree. Check dataset metadata."
                    )
                im = ImageOps.exif_transpose(row["image"]).convert("RGB")
                digest = hashlib.sha256(im.tobytes()).hexdigest()
                if (
                    digest not in seen
                    and min(im.size) >= 16
                    and im.width * im.height <= 16000000
                ):
                    seen.add(digest)
                    split = "val" if real and counts[family] % 3 == 0 else "train"
                    folder = root / family / split / ("nature" if real else "ai")
                    folder.mkdir(parents=True, exist_ok=True)
                    im.save(folder / (digest + ".png"))
                    counts[family] += 1
            if i % 500 == 0:
                print("Scanned", i, dict(counts), flush=True)
            if len(seen) == 6 * n:
                (root / "source.json").write_text(
                    json.dumps(
                        dict(
                            source=SOURCE,
                            revision=revision,
                            split="train",
                            scanned=i,
                            counts=counts,
                            generators=generators,
                            labels=labels,
                        ),
                        indent=2,
                    )
                )
                root.rename(dest)
                print("Ready", dest, dict(counts))
                return
            if i >= limit:
                break
        print("Observed generator counts", dict(observed))
        raise ValueError(f"Insufficient samples {dict(counts)}. No subset published.")


if __name__ == "__main__":
    from datasets import load_dataset
    from huggingface_hub import HfApi

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/tinygen"))
    p.add_argument("--per-generator", type=int, default=300)
    p.add_argument("--limit", type=int, default=30000)
    p.add_argument(
        "--third",
        choices=["ADM", "GLIDE", "SD14", "SD15", "VQDM", "Wukong"],
        default="SD14",
    )
    args = p.parse_args()
    revision = HfApi().dataset_info(SOURCE).sha
    stream = load_dataset(SOURCE, split="train", streaming=True, revision=revision)
    prepare(stream, args.out, args.per_generator, revision, args.limit, args.third)
