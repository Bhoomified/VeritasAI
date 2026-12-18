"""Django adapter for the optional, independently installed image bundle."""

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
    values, info = features(net, [image])[0]
    progress("calibrating")
    evidence = decide(spec, heads, values, info)
    evidence["cutoff"] = spec["minimum"]
    evidence["scope"] = spec["datasets"]
    category = evidence["category"]
    text = {
        "camera": "Likely camera-captured",
        "generated": "Likely AI-generated",
        "edited": "Likely AI-edited",
        "inconclusive": "Inconclusive",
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
        model_version=spec["schema"] + "-" + spec["split_sha256"][:10],
        approach="Image evidence",
        detector="EfficientNet-B0",
        evaluation={"forensics": evidence},
        device=settings.VERITAS_DEVICE,
    )
