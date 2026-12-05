"""Upload security helpers: content sniffing, hashing, rate limiting."""
import hashlib
from datetime import timedelta

from django.conf import settings
from django.utils import timezone

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}


def sniff_container(head: bytes) -> str | None:
    """Identify the container from magic bytes (the client-declared MIME type is not trusted).

    MP4/MOV/M4V : ISO-BMFF 'ftyp' box at offset 4
    AVI         : 'RIFF' .... 'AVI '
    MKV/WebM    : EBML header 1A 45 DF A3
    """
    if len(head) >= 12 and head[4:8] == b"ftyp":
        return "quicktime" if head[8:10] == b"qt" else "mp4"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return "avi"
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return "webm" if b"webm" in head[:64] else "matroska"
    return None


EXT_CONTAINERS = {".mp4": {"mp4", "quicktime"}, ".m4v": {"mp4"}, ".mov": {"quicktime", "mp4"},
                  ".avi": {"avi"}, ".mkv": {"matroska", "webm"}, ".webm": {"webm", "matroska"}}


def read_head(uploaded, n=64) -> bytes:
    pos = uploaded.tell() if hasattr(uploaded, "tell") else 0
    uploaded.seek(0)
    head = uploaded.read(n)
    uploaded.seek(pos)
    return head


def sha256_file(uploaded) -> str:
    digest = hashlib.sha256()
    for chunk in uploaded.chunks():
        digest.update(chunk)
    uploaded.seek(0)
    return digest.hexdigest()


def upload_quota_exceeded(user) -> bool:
    """Per-user upload rate limit (database-backed, works across processes)."""
    from .models import AnalysisRecord
    limit = getattr(settings, "UPLOADS_PER_HOUR", 20)
    since = timezone.now() - timedelta(hours=1)
    return AnalysisRecord.objects.filter(owner=user, created_at__gte=since).count() >= limit


def active_analyses(user) -> int:
    from .models import AnalysisRecord
    return AnalysisRecord.objects.filter(owner=user, status__in=("queued", "processing")).count()
