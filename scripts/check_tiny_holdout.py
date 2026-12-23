"""Evaluate a frozen Tiny-GenImage binary release on a streamed, disjoint pilot."""

import argparse, json, sys
from pathlib import Path
import cv2, numpy as np, torch
from PIL import ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.prepare_tiny_genimage import SOURCE, NAMES, decode
from ml.v3 import load_bundle, features, decide, digest
from ml.v3_train import metrics


def sample(stream, previous, family, n):
    fields = getattr(stream, "features", None) or {}
    names = getattr(fields.get("generator"), "names", None) or NAMES
    labels = getattr(fields.get("label"), "names", None) or ["real", "fake"]
    known = [int(r["phash"], 16) for r in previous]
    counts = [0, 0]
    for i, r in enumerate(stream, 1):
        key = decode(r["generator"], names)
        if key not in ("real", "nature", family.lower()):
            continue
        y = int(key == family.lower())
        if counts[y] >= n:
            continue
        allowed = (
            ("fake", "generated", "ai", "synthetic")
            if y
            else ("real", "camera", "natural", "nature")
        )
        if decode(r["label"], labels) not in allowed:
            raise ValueError("Label mismatch")
        im = np.asarray(ImageOps.exif_transpose(r["image"]).convert("RGB"))
        gray = cv2.resize(
            cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA
        )
        d = cv2.dct(gray.astype("float32"))[:8, :8].flatten()[1:]
        ph = int.from_bytes(np.packbits(d > np.median(d)).tobytes(), "big")
        if any((ph ^ old).bit_count() <= 4 for old in known):
            continue
        known.append(ph)
        counts[y] += 1
        yield y, im
        if sum(counts) % 100 == 0:
            print("Scanned", i, "accepted [real, generated]", counts, flush=True)
        if sum(counts) == 2 * n:
            return
    raise ValueError(
        f"Insufficient disjoint examples for {family}: {counts}. Check source metadata."
    )


def evaluate(bundle, rows):
    spec, heads, net = bundle
    truth, probs, actions = [], [], []
    for y, im in rows:
        v, info = features(net, [im], face_margin=spec["configuration"]["face_margin"])[
            0
        ]
        result = decide(spec, heads, v, info)
        truth.append(y)
        probs.append([result["scores"][k] for k in spec["labels"]])
        actions.append(result["category"])
    y = np.array(truth)
    report = metrics(y, np.asarray(probs))
    report["review_count"] = actions.count("inconclusive")
    report["generated_auto_camera"] = sum(
        int(t == 1 and a == "camera") for t, a in zip(truth, actions)
    )
    report["real_auto_ai"] = sum(
        int(t == 0 and a == "generated") for t, a in zip(truth, actions)
    )
    decided = len(actions) - report["review_count"]
    report["automatic_coverage"] = decided / len(actions)
    errors = report["generated_auto_camera"] + report["real_auto_ai"]
    report["automatic_accuracy"] = 1 - errors / decided if decided else None
    return report


if __name__ == "__main__":
    from datasets import load_dataset

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=["GLIDE", "VQDM", "Wukong"], default="GLIDE")
    args = p.parse_args()
    root = Path("runs/experiment_05/veritasai_outputs")
    source = json.loads(Path("data/tinygen/source.json").read_text())
    dest = Path("Final_Results") / f"Experiment_05_{args.family}_single.json"
    if dest.exists():
        sys.exit(f"Already evaluated: {dest}")
    if not torch.cuda.is_available():
        sys.exit("Activate CUDA environment")
    bundle = load_bundle(root, device="cuda")
    spec = bundle[0]
    splits = root / "splits.json"
    if (
        digest(splits) != spec["split_sha256"]
        or spec["labels"] != ["camera", "generated"]
        or source["source"] != SOURCE
    ):
        sys.exit("Unexpected split, source or labels")
    previous = json.loads(splits.read_text())
    if any(
        args.family.lower() in (r["dataset"].lower(), r["generator"].lower())
        for r in previous
    ):
        sys.exit("Family already present")
    stream = load_dataset(
        SOURCE, revision=source["revision"], split="train", streaming=True
    )
    print("Frozen evaluation on", args.family)
    report = evaluate(bundle, sample(stream, previous, args.family, 300))
    report.update(
        family=args.family,
        revision=source["revision"],
        configuration=spec["configuration_sha256"],
    )
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(report, indent=2, default=float))
    print(
        dest,
        {
            k: report[k]
            for k in (
                "accuracy",
                "recall",
                "roc_auc",
                "confusion",
                "review_count",
                "generated_auto_camera",
                "real_auto_ai",
                "automatic_accuracy",
            )
        },
    )
