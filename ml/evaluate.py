"""LEGACY Phase-1 evaluator for checkpoints produced by ml.train (ResNeXt50 + LSTM, v1 format).

Phase 2 evaluation of v2/v3 checkpoints is built into ml.train_head / ml.finetune
(unified protocol in ml.evaluation). This file is kept so the original baseline remains
reproducible; it now uses the same metric protocol.
"""
import argparse
import json

import torch

from .dataset_loader import VideoManifestDataset
from .evaluation import classification_report
from .model import LSTMClassifier, ModelConfig, ResNeXtFeatureExtractor


def load_v1(checkpoint, device="cpu"):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or "classifier" not in ck or "config" not in ck:
        raise ValueError("not a Phase-1 (ml.train) checkpoint")
    cfg = ModelConfig(**ck["config"])
    ext = ResNeXtFeatureExtractor(use_imagenet_weights=False)
    ext.load_state_dict(ck["feature_extractor"])
    clf = LSTMClassifier(cfg)
    clf.load_state_dict(ck["classifier"])
    return ext.to(device).eval(), clf.to(device).eval(), cfg


def evaluate(manifest, checkpoint, frames=20, threshold=0.5):
    ext, clf, cfg = load_v1(checkpoint)
    dataset = VideoManifestDataset(manifest, frames)
    labels, probabilities = [], []
    with torch.no_grad():
        for images, label, _ in dataset:
            probabilities.append(float(clf.probability(ext(images).unsqueeze(0)).item()))
            labels.append(int(label.item()))
    return classification_report(labels, probabilities, threshold)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--frames", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.manifest, args.checkpoint, args.frames), indent=1, default=float))
