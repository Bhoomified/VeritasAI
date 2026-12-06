from pathlib import Path

from django import forms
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
            raise forms.ValidationError("Choose a video file to analyse.")
        ext = Path(video.name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise forms.ValidationError("Unsupported video extension. Use MP4, MOV, M4V, AVI, MKV or WebM.")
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
        self.container = container
        return video
