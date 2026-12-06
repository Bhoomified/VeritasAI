from django.contrib import admin

from .models import AnalysisRecord


@admin.register(AnalysisRecord)
class AnalysisRecordAdmin(admin.ModelAdmin):
    list_display = ("original_filename", "owner", "status", "result_state", "model_version", "created_at")
    list_filter = ("status", "result_state")
    readonly_fields = ("file_hash", "report", "stage_log")
