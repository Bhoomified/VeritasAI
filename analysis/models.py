import uuid
from pathlib import Path

from django.conf import settings
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models


def private_upload_path(instance, filename):
    """Random, non-guessable storage name; the user's filename is kept only in the DB.
    Prevents path traversal, name collisions and information leakage via filenames."""
    ext = Path(filename).suffix.lower()[:6]
    return f"uploads/{instance.owner_id}/{uuid.uuid4().hex}{ext}"


class AnalysisRecord(models.Model):
    STATUS_CHOICES = [("queued", "Queued"), ("processing", "Processing"), ("completed", "Completed"),
                      ("failed", "Failed"), ("cancelled", "Cancelled")]
    PREDICTION_CHOICES = [("REAL", "Real"), ("FAKE", "Fake")]
    STATE_CHOICES = [
        ("likely_authentic", "Likely Authentic"), ("likely_manipulated", "Likely Manipulated"),
        ("inconclusive", "Inconclusive"), ("insufficient_faces", "Insufficient Facial Evidence"),
        ("unsupported_video", "Unsupported Video"), ("model_unavailable", "Model Unavailable"),
        ("analysis_failed", "Analysis Failed"),
    ]
    STAGES = [
        ("queued", "Queued"), ("loading_model", "Loading model"), ("validating_video", "Validating video"),
        ("extracting_faces", "Detecting and tracking faces"), ("running_model", "Running detector"),
        ("calibrating", "Calibrating decision"), ("done", "Done"),
    ]

    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="analyses")
    media_type = models.CharField(max_length=5, choices=[("video", "Video"), ("image", "Image")], default="video")
    video = models.FileField(upload_to=private_upload_path, blank=True)
    original_filename = models.CharField(max_length=255)
    file_hash = models.CharField(max_length=64, db_index=True)
    file_size = models.BigIntegerField(default=0)
    container = models.CharField(max_length=20, blank=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="queued")
    stage = models.CharField(max_length=30, choices=STAGES, default="queued")
    stage_log = models.JSONField(default=list, blank=True)
    cancel_requested = models.BooleanField(default=False)
    # decision
    result_state = models.CharField(max_length=30, choices=STATE_CHOICES, blank=True, db_index=True)
    prediction = models.CharField(max_length=4, choices=PREDICTION_CHOICES, blank=True)
    probability_fake = models.FloatField(null=True, blank=True, validators=[MinValueValidator(0), MaxValueValidator(1)])
    calibrated = models.BooleanField(default=False)
    threshold = models.FloatField(null=True, blank=True)
    confidence = models.FloatField(null=True, blank=True, validators=[MinValueValidator(0), MaxValueValidator(1)])
    face_ratio = models.FloatField(null=True, blank=True)
    detector = models.CharField(max_length=20, blank=True)
    frame_count = models.PositiveIntegerField(default=0)
    model_version = models.CharField(max_length=150, blank=True)
    report = models.JSONField(default=dict, blank=True)
    processing_duration = models.FloatField(null=True, blank=True)
    error_details = models.TextField(blank=True)
    video_deleted_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["owner", "-created_at"])]

    def __str__(self):
        return f"{self.original_filename} ({self.status})"

    @property
    def is_active(self):
        return self.status in ("queued", "processing")

    @property
    def has_decision(self):
        return self.result_state in ("likely_authentic", "likely_manipulated", "inconclusive")

    @property
    def stage_index(self):
        keys = [k for k, _ in self.STAGES]
        return keys.index(self.stage) if self.stage in keys else 0

    @property
    def state_tone(self):
        return {"likely_authentic": "ok", "likely_manipulated": "alert", "inconclusive": "warn",
                "insufficient_faces": "warn", "unsupported_video": "muted", "model_unavailable": "muted",
                "analysis_failed": "muted"}.get(self.result_state, "muted")
