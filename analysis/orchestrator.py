"""Deterministic analysis orchestrator (ADR-004).

A small explicit state machine drives every analysis:

    queued -> loading_model -> validating_video -> extracting_faces -> running_model
           -> calibrating -> done            (status: completed)
    any stage -> done with result_state = model_unavailable | unsupported_video |
                 insufficient_faces | analysis_failed
    queued -> cancelled  (user request before the worker starts, or between stages)

Stage transitions are reported by the ML pipeline itself (ml.inference.analyse_video calls
`progress(stage)` when it really enters a stage), persisted with timestamps in
AnalysisRecord.stage_log, and polled by the UI – progress is never simulated.

No LLM takes part in the decision. The structured report is generated from model outputs only.
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from django.conf import settings
from django.db import close_old_connections
from django.utils import timezone

from ml.image import analyse_image
from ml.explain import grounded_explanation
from ml.inference import ResultState, analyse_video

from .models import AnalysisRecord
from .agents import execution, escalate, enqueue

log = logging.getLogger("veritasai.analysis")
_EXECUTOR: ThreadPoolExecutor | None = None
_LOCK = threading.Lock()


class Cancelled(Exception):
    pass


def _executor():
    global _EXECUTOR
    with _LOCK:
        if _EXECUTOR is None:
            _EXECUTOR = ThreadPoolExecutor(max_workers=getattr(settings, "ANALYSIS_WORKERS", 1),
                                           thread_name_prefix="veritas-analysis")
        return _EXECUTOR


def _set_stage(record: AnalysisRecord, stage: str, t0: float):
    record.refresh_from_db(fields=["cancel_requested"])
    if record.cancel_requested:
        raise Cancelled()
    record.stage = stage
    record.stage_log = record.stage_log + [{"stage": stage, "t_ms": round((time.perf_counter() - t0) * 1000, 1)}]
    record.save(update_fields=["stage", "stage_log", "updated_at"])


LIMITATIONS = [
    "A video-level detector: it does not localise which pixels or frames were manipulated.",
    "Performance can drop on compression levels, manipulation methods and datasets unlike the training data.",
    "Only the most prominent tracked face is analysed.",
    "A result is statistical evidence, not proof of authenticity or manipulation.",
]


def apply_outcome(record: AnalysisRecord, outcome, started: float):
    d = outcome.to_dict()
    if record.media_type == "video" and not d.get("video"):
        d["video"] = record.report.get("video", {})
    d["media_type"] = record.media_type
    d["limitations"] = LIMITATIONS if record.media_type == "video" else [
        "Facial manipulation only. This detector cannot establish general image authenticity.",
        LIMITATIONS[1], LIMITATIONS[-1]]
    if record.media_type == "image":
        d["metadata"] = record.report.get("metadata", {})
        d["mode"]=record.report.get("mode","portrait")
        evidence = d.get("evaluation", {}).get("forensics")
        if evidence:
            claim = {"Trusted capture assertion": "camera", "Trusted generation assertion": "generated",
                     "Trusted AI editing assertion": "edited"}.get(d["metadata"].get("credentials"))
            if claim and evidence["category"] not in ("inconclusive", claim):
                evidence["category"] = "inconclusive"
                evidence["reasons"].append("Provenance and visual evidence disagree")
                outcome.state = ResultState.INCONCLUSIVE
                d.update(state="inconclusive", state_label="Inconclusive", message="Review conflicting evidence.")
            d["forensics"] = evidence
            d["limitations"] = ["Results depend on training sources and image quality.",
                "Features describe the re-encoded copy. Local residuals do not locate edits.",
                "Metadata presence or absence cannot prove origin.", LIMITATIONS[-1]]
    if outcome.calibrated and outcome.probability_fake is not None:
        d["probability_real"] = 1 - outcome.probability_fake
    d["explanation"] = grounded_explanation(d)          # template, built from d only; never decides
    record.result_state = outcome.state.value
    record.report = d
    record.model_version = outcome.model_version or ""
    record.detector = outcome.detector or ""
    record.face_ratio = outcome.face.get("face_ratio") if outcome.face else None
    record.frame_count = len(outcome.timeline)
    record.probability_fake = outcome.probability_fake
    record.calibrated = outcome.calibrated
    record.threshold = outcome.threshold
    if outcome.state in (ResultState.LIKELY_MANIPULATED, ResultState.LIKELY_AUTHENTIC):
        fake = outcome.state == ResultState.LIKELY_MANIPULATED
        record.prediction = "FAKE" if fake else "REAL"
        # a "confidence" is shown only when the probability is calibrated
        record.confidence = (outcome.probability_fake if fake else 1 - outcome.probability_fake) if outcome.calibrated else None
    else:
        record.prediction, record.confidence = "", None
    record.status = "completed" if outcome.state not in (ResultState.ANALYSIS_FAILED,) else "failed"
    if outcome.state in (ResultState.MODEL_UNAVAILABLE, ResultState.UNSUPPORTED_VIDEO):
        record.error_details = outcome.message
    record.stage = "done"
    record.processing_duration = time.perf_counter() - started


def run(record_id: int):
    """Execute one analysis (worker thread or inline)."""
    close_old_connections()
    started = time.perf_counter()
    try:
        record = AnalysisRecord.objects.get(pk=record_id)
    except AnalysisRecord.DoesNotExist:
        return
    if record.cancel_requested or record.status == "cancelled":
        record.status, record.stage = "cancelled", "done"
        record.save(update_fields=["status", "stage", "updated_at"])
        return
    record.status = "processing"
    record.save(update_fields=["status", "updated_at"])
    try:
        def progress(stage):
            _set_stage(record, stage, started)

        with execution("forensic") as trace:
            if record.media_type == "image":
                mode=record.report.get("mode","detailed" if settings.VERITAS_MODEL_DIR else "portrait")
                if mode!="portrait":
                    from .multievidence import analyse
                    outcome = analyse(record.video.path, progress)
                    if mode=="compare" and outcome.evaluation.get("forensics"):
                        legacy=analyse_image(record.video.path,settings.IMAGE_CHECKPOINT_PATH,lambda stage:None)
                        outcome.evaluation["portrait_baseline"]={"state":legacy.state.label,"score":legacy.probability_fake,
                                                                "model":legacy.model_version}
                else:
                    outcome = analyse_image(record.video.path, settings.IMAGE_CHECKPOINT_PATH, progress)
            else:
                outcome = analyse_video(record.video.path, settings.MODEL_CHECKPOINT_PATH or None,
                                        progress=progress, min_face_ratio=settings.MIN_FACE_RATIO)
            apply_outcome(record, outcome, started)
            record.save()
            if record.status == "failed":
                trace.error = "AnalysisFailed"
        try:
            if record.result_state == "inconclusive":
                if "review" not in settings.DISABLED_AGENTS:
                    with execution("review"):
                        escalate(record)
            else:
                enqueue(record.owner, record.result_state, record)
        except Exception:
            log.exception("Post-processing failed for %s", record.pk)
        log.info("analysis %s finished: %s in %.2fs", record.pk, record.result_state, record.processing_duration)
    except Cancelled:
        record.status, record.stage = "cancelled", "done"
        record.processing_duration = time.perf_counter() - started
        record.save()
    except Exception:                       # never leak internals to the user
        log.exception("analysis %s failed", record_id)
        record.status, record.stage = "failed", "done"
        record.result_state = ResultState.ANALYSIS_FAILED.value
        record.error_details = "The analysis failed unexpectedly. The error was logged for the administrator."
        record.report = {"state": "analysis_failed", "state_label": "Analysis Failed", "message": record.error_details,
                         "limitations": LIMITATIONS}
        record.processing_duration = time.perf_counter() - started
        record.save()
    finally:
        close_old_connections()


def submit(record: AnalysisRecord):
    """Queue an analysis. Synchronous when ANALYSIS_ASYNC is False (tests, single-process demos)."""
    if getattr(settings, "ANALYSIS_ASYNC", False):
        _executor().submit(run, record.pk)
    else:
        run(record.pk)


def request_cancel(record: AnalysisRecord) -> bool:
    if not record.is_active:
        return False
    if record.status == "queued":
        record.status, record.stage = "cancelled", "done"
    record.cancel_requested = True
    record.save(update_fields=["cancel_requested", "status", "stage", "updated_at"])
    return True


def recover_stale(max_age_minutes=30):
    """Mark analyses orphaned by a server restart as failed (called at startup of a worker)."""
    cutoff = timezone.now() - timezone.timedelta(minutes=max_age_minutes)
    return AnalysisRecord.objects.filter(status__in=("queued", "processing"), updated_at__lt=cutoff).update(
        status="failed", stage="done", result_state=ResultState.ANALYSIS_FAILED.value,
        error_details="The analysis was interrupted (server restart). Please upload again.")
