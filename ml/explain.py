"""Grounded, template-based explanation of an analysis result (RD-21).

The explanation layer turns fields that the detector ALREADY produced into plain-language sentences.
It is deliberately not a language model and it never decides anything:

* input  = the stored report (``AnalysisOutcome.to_dict()``) and the checkpoint's evaluation summary;
* output = sentences whose every number is copied from that input (``facts`` lists them), plus the
  unchanged result state;
* it cannot change the state, the probability, the threshold or the band, and it says so;
* it never claims localisation (which frames or pixels were edited) and never calls a result proof.

An optional LLM rewrite (not shipped: no API access in this project) would have to receive ONLY the
``facts`` dict and be checked by ``verify`` below, which rejects any output whose state or numbers
are not in the facts.
"""
from __future__ import annotations

import re

GENERATOR = "template-v1"
DECIDED = {"likely_manipulated", "likely_authentic"}
STREAM_NAMES = {"appearance": "appearance (single-frame texture and shape)",
                "motion": "temporal (frame-to-frame feature changes)",
                "frequency": "frequency (FFT spectrum of the face crop)"}


def _pct(x, d=0):
    return f"{100 * float(x):.{d}f}%"


def grounded_explanation(report: dict) -> dict:
    """Return {"generator", "decides", "state", "sentences", "facts"} built only from `report`."""
    state = report.get("state", "")
    facts: dict = {"state": state}
    screen=report.get("evaluation",{}).get("frame_screen")
    if screen:
        lines=[f"Meso4 averaged {screen['samples']} face scores. Mean raw score {screen['mean']:.3f}.",
               "Higher scores indicate more resemblance to face swaps. Temporal manipulation and full video generation were not assessed."]
        return {"generator":GENERATOR,"decides":False,"state":state,"facts":dict(facts,**screen),"sentences":lines}
    if report.get("forensics"):
        ev = report["forensics"]
        lines = [report["message"], *ev["reasons"],
                 f"Validation cutoff {ev['cutoff']:.2%}. Score distribution depends on the training domains.",
                 "Training sources: " + ", ".join(ev["scope"])]
        return {"generator": GENERATOR, "decides": False, "state": state, "facts": facts, "sentences": lines}
    s: list[str] = []
    p, thr, band = report.get("probability_fake"), report.get("threshold"), report.get("band")
    face = report.get("face") or {}
    ev = report.get("evaluation") or {}

    if state in DECIDED or state == "inconclusive":
        facts.update(probability_fake=p, threshold=thr, band=band, calibrated=bool(report.get("calibrated")))
        kind = "calibrated probability of manipulation" if report.get("calibrated") else "uncalibrated model score"
        s.append(f"The model's {kind} for this upload is {_pct(p, 1)}.")
        lo, hi = max(0.0, thr - band), min(1.0, thr + band)
        facts.update(band_low=lo, band_high=hi)
        if state == "inconclusive":
            s.append(f"This lies inside the inconclusive range {_pct(lo, 1)}–{_pct(hi, 1)} around the decision threshold "
                     f"{_pct(thr, 1)}, which was set on validation data so that decided results keep an error rate near "
                     f"the target; the system therefore does not state a conclusion.")
        else:
            side = "above" if state == "likely_manipulated" else "below"
            s.append(f"This is {side} the decision threshold {_pct(thr, 1)} and outside the inconclusive range "
                     f"{_pct(lo, 1)}–{_pct(hi, 1)}, so the result is reported as "
                     f"\"{'likely manipulated' if state == 'likely_manipulated' else 'likely authentic'}\".")
    elif state == "insufficient_faces" and report.get("media_type") == "image":
        s.append("No suitable face was found. No score was computed.")
    elif state == "insufficient_faces":
        facts["face_ratio"] = face.get("face_ratio")
        s.append(f"A usable face was found in {_pct(face.get('face_ratio') or 0)} of the sampled frames, which is below "
                 f"the minimum the model was validated for, so no score was computed.")
    else:
        s.append("No model score was produced for this upload, so there is nothing to explain beyond the message above.")

    if face.get("face_ratio") is not None and state != "insufficient_faces":
        facts["face_ratio"] = face["face_ratio"]
        s.append(f"A face was tracked in {_pct(face['face_ratio'])} of the sampled frames.")
    if face.get("multi_face_frames"):
        facts["multi_face_frames"] = face["multi_face_frames"]
        s.append(f"{face['multi_face_frames']} sampled frames contained more than one face; only the tracked face was analysed.")

    gates = (report.get("streams") or {}).get("gates")
    if gates:
        top = max(gates, key=gates.get)
        facts["gates"] = gates
        s.append(f"The fusion layer gave the most weight to the {STREAM_NAMES.get(top, top)} stream "
                 f"({_pct(gates[top])}). Gate weights describe how the model combined its inputs for this upload; "
                 f"they are not evidence that a particular region or frame was edited.")

    if ev.get("test_roc_auc") is not None:
        facts.update(test_roc_auc=ev["test_roc_auc"], test_dataset=ev.get("dataset", ""))
        s.append(f"On its held-out test set ({ev.get('dataset') or 'see the research page'}) this model reached a ROC-AUC "
                 f"of {float(ev['test_roc_auc']):.3f}; it can be wrong, especially on inputs unlike its training data.")
    if state in DECIDED or state == "inconclusive":
        s.append("This is statistical evidence from one detector, not proof, and it does not show which frames or "
                 "pixels were manipulated.")
    return {"generator": GENERATOR, "decides": False, "state": state, "sentences": s, "facts": facts}


_NUM = re.compile(r"(\d+(?:\.\d+)?)%")


def verify(text: str, facts: dict) -> bool:
    """Accept a (possibly LLM-written) explanation only if every percentage in it equals a fact
    (to the shown precision) and it does not assert a state other than ``facts['state']``."""
    allowed = set()

    def add(v):
        if isinstance(v, bool) or v is None:
            return
        if isinstance(v, (int, float)):
            for d in (0, 1):
                allowed.add(f"{100 * float(v):.{d}f}")
        elif isinstance(v, dict):
            for x in v.values():
                add(x)

    for v in facts.values():
        add(v)
    if any(m not in allowed for m in _NUM.findall(text)):
        return False
    low = text.lower()
    claims = {"likely_manipulated": "likely manipulated", "likely_authentic": "likely authentic"}
    for st, phrase in claims.items():
        if phrase in low and facts.get("state") != st:
            return False
    banned = ("proves", "proof that", "definitely", "certainly fake", "certainly real", "this frame was", "these pixels")
    return not any(b in low for b in banned)
