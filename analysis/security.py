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


IMAGE_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}
ALLOWED_EXTENSIONS.update(IMAGE_FORMATS)


def clean_image(upload, fmt, lossless=False):
    """Decode fully and re-encode only oriented pixels, with no original metadata."""
    from io import BytesIO
    from django.core.files.uploadedfile import SimpleUploadedFile
    from PIL import Image, ImageOps
    from .provenance import inspect_credentials

    limit = settings.MAX_IMAGE_MB * 1024**2
    mime = "image/" + fmt.lower()
    if upload.size > limit or upload.content_type not in (mime, "application/octet-stream", ""):
        raise ValueError
    with Image.open(upload, formats=[fmt]) as im:
        if (im.width * im.height > settings.MAX_IMAGE_PIXELS or max(im.size) > 12000
                or min(im.size) < 16 or getattr(im, "n_frames", 1) != 1):
            raise ValueError
        im.verify()
    upload.seek(0)
    with Image.open(upload, formats=[fmt]) as im:
        # Do not persist camera identifiers, location, free text or original bytes.
        hints = {"exif": bool(im.info.get("exif")), "xmp": any("xmp" in key.lower() for key in im.info),
                 "format": fmt, "credentials": "Signature not verified"}
        # Only presence indicators leave this parser. Never retain free text or GPS.
        tags=im.getexif()
        hints.update(camera_tags=bool(tags.get(271) or tags.get(272)),software_tag=bool(tags.get(305)),
                     creation_tag=bool(tags.get(306)),iptc=bool(im.info.get("photoshop")),
                     generation_hint=bool({"parameters","prompt","workflow"} & set(im.info)))
        # Bound decoded work for high-resolution phone photos before inference.
        large = im.width * im.height > 16_000_000 or max(im.size) > 8192
        if large:
            im.thumbnail((4000, 4000), Image.Resampling.LANCZOS)
            hints["resized"] = True
        pixels = ImageOps.exif_transpose(im).convert("RGB")
        pixels.info.clear()
        buf = BytesIO()
        if lossless:
            # Lossless sanitized copy for pixel parity with v3 training.
            pixels.save(buf,"PNG")
        else:
            pixels.save(buf, fmt, quality=95)
    if buf.tell() > limit:
        raise ValueError
    cleaned = SimpleUploadedFile(upload.name + ".png" if lossless else upload.name,
                                 buf.getvalue(), content_type="image/png" if lossless else mime)
    hints["credentials"] = inspect_credentials(upload, mime)
    cleaned.hints = hints
    return cleaned


def check_video(upload):
    import tempfile
    import cv2

    from pathlib import Path

    # Close the writer before FFmpeg reopens the file, including on Windows.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / ("clip" + Path(upload.name).suffix.lower())
        with path.open("wb") as tmp:
            for chunk in upload.chunks():
                tmp.write(chunk)
        upload.seek(0)
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        try:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            pixels = width * height
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not 0 < pixels <= 33554432 or frames <= 0 or not cap.read()[0]:
                raise ValueError
            if frames > 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frames - 1)
                if not cap.read()[0]:
                    raise ValueError
            metadata = dict(width=width, height=height, frames=frames)
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps > 0:
                metadata["duration_s"] = round(frames / fps, 2)
            return metadata
        finally:
            cap.release()
