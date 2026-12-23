"""Run periodically. A claimed job is never automatically replayed after a crash."""
from datetime import timedelta

from django.conf import settings
from django.core import signing
from django.core.cache import cache
from django.core.mail import EmailMessage
from django.core.management.base import BaseCommand
from django.urls import reverse
from django.utils import timezone

from analysis.agents import execution, sweep
from analysis.models import Delivery, MailPreference


def message(job):
    if job.address != job.user.email or not job.user.is_active:
        return
    if job.event == "verify":
        if not MailPreference.objects.filter(user=job.user,enabled=True).exists():
            return
        token = signing.dumps([job.user_id, job.address], salt="mail")
        link = settings.PUBLIC_ORIGIN + reverse("analysis:verify", args=[token])
        return "Confirm VeritasAI alerts", f"Sign in and confirm within one day: {link}"
    if not MailPreference.objects.filter(user=job.user, enabled=True, verified=job.address).exists():
        return
    r = job.record
    if job.event == "assigned":
        if (not job.user.has_perm("analysis.verify_media") or r.review.reviewer_id != job.user_id
                or r.review.status != "assigned"):
            return
        return "VeritasAI review assigned", f"Case #{r.review.pk}: {settings.PUBLIC_ORIGIN}/reviews/"
    if job.user_id != r.owner_id:
        return
    subject = ("VeritasAI — Potential Manipulation Detected" if job.event == "likely_manipulated"
               else "VeritasAI — Analysis update")
    score = f"Calibrated manipulation probability {r.probability_fake:.1%}" if r.calibrated else ""
    link = settings.PUBLIC_ORIGIN + reverse("analysis:detail", args=[r.pk])
    result = r.report.get("message") if r.report.get("forensics") else r.get_result_state_display()
    if r.result_state == "inconclusive":
        result = "Inconclusive. Open your report to review the evidence."
    update = ""
    if job.event in ("authentic", "manipulated", "uncertain") and hasattr(r, "review"):
        update = r.review.get_status_display()
    return subject, (f"Analysis #{r.pk} · {r.original_filename}\nModel result: {result}\n"
                     f"{score}\n{update}\n{link}\n"
                     "A flag means possible manipulation. Scores near the threshold are uncertain. "
                     "Automated detection is not definitive proof.")


def deliver(pk):
    now = timezone.now()
    if not Delivery.objects.filter(pk=pk, status="pending", due__lte=now).update(status="sending", updated=now):
        return
    job = Delivery.objects.get(pk=pk)
    job.attempts += 1
    try:
        with execution("notification"):
            payload = message(job)
            if payload:
                mail = EmailMessage(*payload, to=[job.address],
                                    headers={"Message-ID": f"<veritas-{job.pk}@{settings.DEFAULT_FROM_EMAIL.split('@')[-1]}>"})
                if mail.send() != 1:
                    raise RuntimeError("Backend rejected delivery")
                if settings.DEMO_MAIL=="preview":
                    cache.set(f"demo-message:{job.user_id}:{job.pk}",payload,timeout=86400)
                    job.status="previewed"
                else:
                    job.status = "sent"
            else:
                job.status = "suppressed"
    except Exception as exc:
        job.errors.append([now.isoformat(), type(exc).__name__])
        job.status = "pending" if job.attempts < 5 else "failed"
        job.due = now + timedelta(minutes=2**job.attempts)
    job.save()


class Command(BaseCommand):
    def handle(self, **options):
        if "review" not in settings.DISABLED_AGENTS:
            sweep()
        if "notification" not in settings.DISABLED_AGENTS:
            for pk in list(Delivery.objects.filter(status="pending", due__lte=timezone.now())
                           .order_by("due").values_list("pk", flat=True)[:100]):
                deliver(pk)
