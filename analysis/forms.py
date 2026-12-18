from pathlib import Path

from django import forms
from PIL import Image
import cv2
from .security import IMAGE_FORMATS, clean_image, check_video
from django.conf import settings

from .models import AnalysisRecord
from .security import ALLOWED_EXTENSIONS, EXT_CONTAINERS, read_head, sniff_container


class VideoUploadForm(forms.ModelForm):
    class Meta:
        model = AnalysisRecord
        fields = ("video",)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["video"].required = True
        self.fields["video"].widget.attrs.update({"accept": ",".join(sorted(ALLOWED_EXTENSIONS)) + ",video/*"})

    def clean_video(self):
        video = self.cleaned_data.get("video")
        if not video:
            raise forms.ValidationError("Choose a media file to analyse.")
        ext = Path(video.name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise forms.ValidationError("Unsupported extension. Use PNG, JPG, JPEG, MP4, MOV, M4V, AVI, MKV or WebM.")
        if ext in IMAGE_FORMATS:
            self.container = IMAGE_FORMATS[ext].lower()
            self.instance.media_type = "image"
            try:
                mode=self.data.get("mode","detailed") if settings.VERITAS_MODEL_DIR else "portrait"
                if settings.VERITAS_MODEL_DIR:
                    from .model_registry import legacy_available
                    if mode not in {"portrait","detailed","compare"} or (mode!="detailed" and not legacy_available()):
                        raise forms.ValidationError("Select an available image mode.")
                cleaned = clean_image(video, IMAGE_FORMATS[ext], lossless=mode!="portrait")
                self.instance.report = {"metadata": cleaned.hints,"mode":mode}
                return cleaned
            except (ValueError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
                raise forms.ValidationError("Invalid, oversized or damaged image.") from exc
        if video.size > settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024:
            raise forms.ValidationError(f"Video must be smaller than {settings.MAX_UPLOAD_SIZE_MB} MB.")
        if video.size < 1024:
            raise forms.ValidationError("The file is too small to be a video.")
        content_type = getattr(video, "content_type", "") or ""
        if content_type and not content_type.startswith("video/") and content_type != "application/octet-stream":
            raise forms.ValidationError("The uploaded file is not recognised as a video.")
        container = sniff_container(read_head(video))
        if container is None or container not in EXT_CONTAINERS[ext]:
            raise forms.ValidationError("The file content does not match a supported video container.")
        mime_types = {
            "mp4": {"video/mp4", "video/x-m4v", "video/quicktime"},
            "quicktime": {"video/mp4", "video/quicktime"},
            "avi": {"video/x-msvideo", "video/avi"},
            "webm": {"video/webm"}, "matroska": {"video/x-matroska"},
        }
        if content_type not in mime_types[container] | {"", "application/octet-stream"}:
            raise forms.ValidationError("Video MIME type does not match its contents.")
        try:
            self.instance.report = {"video": check_video(video)}
        except (ValueError, cv2.error) as exc:
            raise forms.ValidationError("Cannot decode this video.") from exc
        self.container = container
        return video
