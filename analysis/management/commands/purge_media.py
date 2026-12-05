"""Data-retention job: delete uploaded videos older than VIDEO_RETENTION_DAYS (reports are kept).

    python manage.py purge_media            # use settings.VIDEO_RETENTION_DAYS
    python manage.py purge_media --days 0   # delete every stored upload of finished analyses
Schedule with cron / a systemd timer in production.
"""
from datetime import timedelta

from django.conf import settings
from django.core.management.base import BaseCommand
from django.utils import timezone

from analysis.models import AnalysisRecord
from analysis.orchestrator import recover_stale


class Command(BaseCommand):
    help = "Delete uploaded videos past the retention period and recover stale analyses."

    def add_arguments(self, parser):
        parser.add_argument("--days", type=int, default=None)

    def handle(self, *args, **opts):
        days = settings.VIDEO_RETENTION_DAYS if opts["days"] is None else opts["days"]
        cutoff = timezone.now() - timedelta(days=days)
        n = 0
        for r in AnalysisRecord.objects.filter(created_at__lte=cutoff, video_deleted_at__isnull=True).exclude(video=""):
            if r.is_active:
                continue
            r.video.delete(save=False)
            r.video_deleted_at = timezone.now()
            r.save(update_fields=["video", "video_deleted_at", "updated_at"])
            n += 1
        stale = recover_stale()
        self.stdout.write(f"deleted {n} uploaded videos older than {days} days; recovered {stale} stale analyses")
