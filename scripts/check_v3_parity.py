"""Check trusted training export against Django upload preprocessing and scoring."""

from pathlib import Path
from tempfile import TemporaryDirectory
import argparse, json, os, sys, time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("DJANGO_DEBUG", "True")
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "veritasai.settings")
import django

django.setup()
from django.test import override_settings
from django.core.files.uploadedfile import SimpleUploadedFile
from analysis.security import clean_image
from analysis.multievidence import analyse
from ml.v3 import load_bundle, features, decide
from ml.v3_data import rgb
from PIL import Image
import numpy as np


def compare(folder, path):
    spec, heads, model = load_bundle(folder)
    original = rgb(path)
    values, info = features(
        model, [original], face_margin=spec["configuration"]["face_margin"]
    )[0]
    expected = decide(spec, heads, values, info)
    with Image.open(path) as im:
        fmt = im.format
    upload = SimpleUploadedFile(
        path.name, path.read_bytes(), content_type="image/" + fmt.lower()
    )
    with TemporaryDirectory() as tmp, override_settings(
        VERITAS_MODEL_DIR=str(folder), VERITAS_DEVICE="cpu"
    ):
        clean = clean_image(upload, fmt, lossless=True)
        stored = Path(tmp) / "clean.png"
        stored.write_bytes(clean.read())
        np.testing.assert_array_equal(original, rgb(stored))
        actual = analyse(stored, lambda stage: None).evaluation["forensics"]
        latencies = []
        for _ in range(5):
            start = time.perf_counter()
            analyse(stored, lambda stage: None)
            latencies.append(1000 * (time.perf_counter() - start))
    diff = max(abs(v - actual["scores"][n]) for n, v in expected["scores"].items())
    if expected["category"] != actual["category"] or diff > 1e-5:
        raise AssertionError("Inference parity failure")
    return dict(
        format=fmt,
        maximum_score_difference=diff,
        category_matched=True,
        warm_median_cpu_ms=round(float(np.median(latencies)), 2),
        repetitions=5,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([compare(args.folder, p) for p in args.images], indent=2))
