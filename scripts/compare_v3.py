"""Post-hoc diagnostics only. Read the frozen run cache, never alter its release."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.v3 import component, stack, logits, digest
from ml.v3_train import fit, metrics, write


def run(work):
    out = work / "veritasai_outputs"

    def read(name):
        return json.loads((out / name).read_text())

    spec = read("manifest.json")
    if digest(out / "splits.json") != spec["split_sha256"]:
        raise ValueError("Split manifest changed")
    rows = read("splits.json")
    cache = (
        work
        / "cache"
        / spec["schema"]
        / ("amp" if spec["amp"] else "fp32")
        / spec["configuration_sha256"]
    )
    if spec["configuration"]["epochs"]:
        cache = cache / digest(cache / "best.pt")
    labels = spec["labels"]
    heads = read("heads.json")
    names = spec["feature_order"]
    rows = [r for r in rows if r["split"] != "external"]
    y = np.array([labels.index(r["label"]) for r in rows])
    values = [json.loads((cache / (r["sha"] + ".json")).read_text())[0] for r in rows]
    parts = [component(heads["branches"], v, len(labels)) for v in values]

    def ids(part):
        return [i for i, r in enumerate(rows) if r["split"] == part]

    f, t = ids("fusion"), ids("test")
    z = np.stack([stack(s) for s in parts])
    p = softmax(logits(heads["fusion"], z) / spec["temperature"], axis=1)
    report = {"clean_transform_reference": metrics(y[t[:256]], p[t[:256]])}

    def evaluate(key, ref, pred):
        report[key] = dict(
            n=len(ref),
            accuracy=accuracy_score(ref, pred),
            macro_f1=f1_score(ref, pred, average="macro"),
        )

    for n in names:
        reduced = [{k: v for k, v in part.items() if k != n} for part in parts]
        vectors = np.stack([stack(s) for s in reduced])
        head = fit(vectors[f], y[f])
        evaluate("without_" + n, y[t], logits(head, vectors[t]).argmax(1))
    for pair in [("face", "whole"), ("face", "frequency"), ("whole", "noise")]:
        if set(pair) <= set(names):
            vectors = np.stack([stack({n: s[n] for n in pair}) for s in parts])
            head = fit(vectors[f], y[f])
            evaluate("+".join(pair), y[t], logits(head, vectors[t]).argmax(1))
    for name in ["whole", "frequency", "noise", "patch"]:
        x = np.asarray([v[name] for v in values])
        idx = ids("train")
        candidates = {
            "linear_svm": LinearSVC(C=0.1, random_state=42),
            "small_mlp": MLPClassifier(
                hidden_layer_sizes=(32,), random_state=42, max_iter=150
            ),
        }
        if name in ("frequency", "noise"):
            candidates["boosting"] = HistGradientBoostingClassifier(
                max_iter=80, random_state=42
            )
        for tag, model in candidates.items():
            probe = make_pipeline(StandardScaler(), model).fit(x[idx], y[idx])
            evaluate(name + "/" + tag, y[t], probe.predict(x[t]))
    if min(np.bincount(y[f])) >= 50:
        meta = make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(8,), alpha=0.1, max_iter=400, random_state=42
            ),
        )
        evaluate("fusion_mlp", y[t], meta.fit(z[f], y[f]).predict(z[t]))
    write(out / "ablations.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    run(parser.parse_args().work)
