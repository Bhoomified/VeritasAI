"""Explicit, local workflow transitions with a durable execution ledger."""
import time
from contextlib import contextmanager
from datetime import timedelta

from django.conf import settings
from django.core.exceptions import PermissionDenied
from django.db import transaction
from django.db.models import Avg, Count, Max, Q
from django.utils import timezone

from .models import AgentRun, AnalysisRecord, Delivery, MailPreference, Review, ReviewEvent


@contextmanager
def execution(agent):
    if agent in settings.DISABLED_AGENTS:
        raise PermissionDenied("Workflow disabled")
    run = AgentRun.objects.create(agent=agent)
    start = time.monotonic()
    try:
        yield run
    except Exception as exc:
        run.error = type(exc).__name__
        raise
    finally:
        run.seconds = time.monotonic() - start
        run.save()


def activity():
    pending = {
        "forensic": AnalysisRecord.objects.filter(status__in=["queued", "processing"]).count(),
        "review": Review.objects.filter(status__in=["pending", "assigned"]).count(),
        "notification": Delivery.objects.filter(status__in=["pending", "sending"]).count(),
        "report": 0,
    }
    for agent, count in pending.items():
        runs = AgentRun.objects.filter(agent=agent)
        yield dict(name=agent, pending=count, enabled=agent not in settings.DISABLED_AGENTS,
                   error=runs.exclude(error="").order_by("-pk").values_list("error", flat=True).first(),
                   **runs.aggregate(total=Count("pk"), last=Max("started"), mean=Avg("seconds"),
                                    success=Count("pk", filter=Q(error="", seconds__isnull=False)),
                                    failed=Count("pk", filter=~Q(error=""))))


def enqueue(user, event, record=None):
    if not user.email:
        return
    if event != "verify" and not MailPreference.objects.filter(
            user=user, enabled=True, verified=user.email).exists():
        return
    ref = record.pk if record else int(time.time() // 60)
    Delivery.objects.get_or_create(key=f"{user.pk}:{ref}:{event}", defaults=dict(
        user=user, address=user.email, record=record, event=event, due=timezone.now()))


def start_result_mail(user):
    """First sign-in starts confirmation. Subsequent sign-ins respect opt-outs."""
    if not user.email or "notification" in settings.DISABLED_AGENTS:
        return
    pref, created = MailPreference.objects.get_or_create(user=user, defaults={"enabled": True})
    if pref.enabled and pref.verified != user.email:
        recent = Delivery.objects.filter(user=user, event="verify", address=user.email,
                                         updated__gte=timezone.now()-timedelta(hours=1))
        if created or not recent.exists():
            enqueue(user, "verify")


def audit(case, action, actor=None):
    ReviewEvent.objects.create(analysis_id=case.record_id, actor_id=actor, action=action)


@transaction.atomic
def escalate(record):
    if record.result_state != "inconclusive" or record.status != "completed":
        return
    reason = record.report.get("message") or "Inconclusive evidence"
    case, created = Review.objects.get_or_create(record=record, defaults={"reason": reason[:200]})
    if created:
        audit(case, "pending")
    return case


def transition(user, pk, action, notes):
    with execution("review"), transaction.atomic():
        case = Review.objects.select_for_update().get(pk=pk)
        record = case.record
        if (not user.has_perm("analysis.verify_media") or user.pk == record.owner_id
                or not record.video or record.video_deleted_at):
            raise PermissionDenied
        if action == "assigned" and case.status == "pending":
            case.reviewer = user
            enqueue(user, "assigned", record)
        elif (case.reviewer_id == user.pk and case.status == "assigned"
              and action in Review.DECISIONS and 0 < len(notes.strip()) <= 4000):
            case.notes = notes.strip()
            enqueue(record.owner, action, record)
        else:
            raise PermissionDenied
        case.status = action
        case.save()
        audit(case, action, user.pk)


def sweep():
    with execution("review"):
        old = timezone.now() - timedelta(hours=48)
        for pk in Review.objects.filter(status="assigned", updated__lt=old).values_list("pk", flat=True):
            with transaction.atomic():
                case = Review.objects.select_for_update().filter(pk=pk, status="assigned", updated__lt=old).first()
                if case:
                    audit(case, "expired", case.reviewer_id)
                    case.status, case.reviewer = "pending", None
                    case.save()
