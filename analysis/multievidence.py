"""Django adapter for the optional, independently installed image bundle."""

from time import perf_counter
from scipy.special import softmax
from django.conf import settings
from ml.inference import ResultState, AnalysisOutcome
from ml.v3 import active, features, decide
from ml.v3_data import rgb


def deployed():
    return active(settings.VERITAS_MODEL_DIR, settings.VERITAS_DEVICE)


def analyse(path, progress):
    progress("loading_model")
    try:
        spec, heads, net = deployed()
    except Exception:
        return AnalysisOutcome(
            ResultState.MODEL_UNAVAILABLE,
            "Image bundle missing or invalid. Run verify_models.",
        )
    progress("extracting_faces")
    image = rgb(path)
    progress("running_model")
    started = perf_counter()
    params = dict(
        face_margin=spec["configuration"]["face_margin"],
        face_head=heads["branches"].get("face"),
    )
    try:
        values, info = features(net, [image], **params)[0]
    except (RuntimeError, NotImplementedError):
        if next(net.parameters()).device.type == "cpu":
            raise
        spec, heads, net = active(settings.VERITAS_MODEL_DIR, "cpu")
        values, info = features(net, [image], **params)[0]
    extraction_ms = round((perf_counter() - started) * 1000, 2)
    progress("calibrating")
    evidence = decide(spec, heads, values, info)
    evidence["configuration_sha256"] = spec["configuration_sha256"]
    evidence["extraction_ms"] = extraction_ms
    evidence["modules"] = []
    descriptions = {
        "clip": "Frozen CLIP ViT-B/32 representation of the full image.",
        "face": "Mean embedding of the detected face crops. Individual crop logits are exploratory.",
        "whole": "The entire image contributes, including background, clothing and objects.",
        "frequency": "FFT and DCT describe the distribution of texture across scales.",
        "noise": "Residual statistics can change with denoising and compression.",
        "patch": "Pooled local features describe texture variation across the photograph.",
    }
    if "clip" not in heads["branches"]:
        descriptions.pop("clip")
    for name, description in descriptions.items():
        raw = evidence["branch_logits"].get(name)
        t = spec["branch_temperature"].get(name)
        evidence["modules"].append(
            dict(
                name=name,
                available=raw is not None,
                version=spec["schema"],
                explanation=description,
                raw=raw,
                scope=spec["datasets"],
                vote=evidence["votes"].get(name),
                scores=(
                    dict(zip(spec["labels"], softmax([v / t for v in raw]).tolist()))
                    if raw is not None and t
                    else None
                ),
            )
        )
    evidence["cutoff"] = spec["minimum"]
    evidence["scope"] = spec["datasets"]
    category = evidence["category"]
    text = {
        "camera": "Likely camera-captured",
        "generated": "Likely AI-generated",
        "edited": "Likely AI-edited",
        "inconclusive": ". ".join(evidence["reasons"]) + ".",
    }[category]
    if (
        "Binary training cannot separate generation from editing" in evidence["reasons"]
        and len(evidence["reasons"]) == 1
    ):
        text = "AI involvement suspected — modification type undetermined."
    state = {
        "camera": ResultState.LIKELY_AUTHENTIC,
        "inconclusive": ResultState.INCONCLUSIVE,
    }.get(category, ResultState.LIKELY_MANIPULATED)
    return AnalysisOutcome(
        state,
        text,
        model_version=spec["schema"] + "-" + spec["configuration_sha256"][:10],
        approach="Image evidence",
        detector=(
            "EfficientNet-B0 + CLIP"
            if "clip" in heads["branches"]
            else "EfficientNet-B0"
        ),
        evaluation={"forensics": evidence},
        device=str(next(net.parameters()).device),
    )
