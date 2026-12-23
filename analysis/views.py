from datetime import timedelta, date
from django.contrib.auth.decorators import permission_required
from django.core import signing
from .models import Review, MailPreference, Delivery
from django.core.cache import cache
from .agents import activity, enqueue, execution, transition
from .reports import report_pdf
import mimetypes

from django.conf import settings
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.paginator import Paginator
from django.db.models import Avg, Count, Q
from django.http import FileResponse, Http404, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.views.decorators.http import require_GET, require_POST

from . import orchestrator
from .forms import VideoUploadForm
from .model_registry import active_image_model, active_model, research_summary
from .models import AnalysisRecord
from .security import ALLOWED_EXTENSIONS, active_analyses, sha256_file, upload_quota_exceeded


def _owned(request, pk):
    return get_object_or_404(AnalysisRecord, pk=pk, owner=request.user)


def _detectors():
    return {"model": active_model(), "image_model": active_image_model()}


def landing(request):
    return render(request, "landing.html", {"research": research_summary(), **_detectors()})


def research(request):
    return render(request, "analysis/research.html", {"research": research_summary(), **_detectors()})


@login_required
def dashboard(request):
    qs = AnalysisRecord.objects.filter(owner=request.user)
    counts = dict(qs.values_list("result_state").annotate(n=Count("id")).order_by())
    total, active = qs.count(), qs.filter(status__in=("queued", "processing")).count()
    undecided = total - active - counts.get("likely_authentic", 0) - counts.get("likely_manipulated", 0)
    return render(request, "analysis/dashboard.html", {
        "forensic_counts":qs.aggregate(
            camera=Count("id",filter=Q(report__forensics__category="camera")),
            generated=Count("id",filter=Q(report__forensics__category="generated")),
            edited=Count("id",filter=Q(report__forensics__category="edited")),
            pending=Count("id",filter=Q(review__status__in=("pending","assigned"))),
            duration=Avg("processing_duration")),
        "mail_mode":settings.DEMO_MAIL, "latest_mail":Delivery.objects.filter(user=request.user).order_by("-pk").first(),
        "agents": activity() if request.user.is_staff else [], "recent": qs[:6], "total": total, "counts": counts, "active": active, "undecided": undecided,
        **_detectors(), "formats": sorted(e.lstrip(".").upper() for e in ALLOWED_EXTENSIONS),
        "max_upload_size_mb": settings.MAX_UPLOAD_SIZE_MB,
    })


@login_required
def upload(request):
    wants_json = request.headers.get("x-requested-with") == "XMLHttpRequest"
    form = VideoUploadForm(request.POST, request.FILES) if request.method == "POST" else VideoUploadForm()
    if request.method == "POST":
        if upload_quota_exceeded(request.user):
            form.add_error(None, f"Upload limit reached ({settings.UPLOADS_PER_HOUR} per hour). Please try again later.")
        elif active_analyses(request.user) >= settings.MAX_ACTIVE_ANALYSES:
            form.add_error(None, "You already have an analysis in progress. Wait for it to finish or cancel it.")
        elif form.is_valid():
            record = form.save(commit=False)
            record.owner = request.user
            record.original_filename = request.FILES["video"].name[:255]
            record.file_hash = sha256_file(record.video)
            record.file_size = record.video.size
            record.container = getattr(form, "container", "")
            record.save()
            orchestrator.submit(record)
            if wants_json:
                return JsonResponse({"ok": True, "redirect": f"/analysis/{record.pk}/"})
            return redirect("analysis:detail", pk=record.pk)
        if wants_json:
            errs = [str(e) for errs in form.errors.values() for e in errs]
            if settings.DEBUG:
                print("Upload rejected:", " ".join(errs))
            return JsonResponse({"ok": False, "errors": errs}, status=400)
    return render(request, "analysis/upload.html", {
        "form": form, "max_upload_size_mb": settings.MAX_UPLOAD_SIZE_MB, **_detectors(),
        "formats": sorted(e.lstrip(".").upper() for e in ALLOWED_EXTENSIONS),
        "max_image_mb": settings.MAX_IMAGE_MB, "extensions": ",".join(sorted(ALLOWED_EXTENSIONS)), "quota": settings.UPLOADS_PER_HOUR})


@login_required
def history(request):
    qs = AnalysisRecord.objects.filter(owner=request.user)
    q = request.GET.get("q", "").strip()[:100]
    state = request.GET.get("state", "")
    if q:
        qs = qs.filter(Q(original_filename__icontains=q) | Q(model_version__icontains=q))
    if state in dict(AnalysisRecord.STATE_CHOICES):
        qs = qs.filter(result_state=state)
    elif state == "active":
        qs = qs.filter(status__in=("queued", "processing"))
    sort=request.GET.get("sort","newest")
    order={"oldest":"created_at","name":"original_filename","duration":"-processing_duration"}.get(sort,"-created_at")
    day=request.GET.get("day","")
    if day:
        try:
            qs=qs.filter(created_at__date=date.fromisoformat(day))
        except ValueError:
            day=""
    category=request.GET.get("category","")
    if category in ("camera","edited","generated","inconclusive"):
        qs=qs.filter(report__forensics__category=category)
    query=request.GET.copy()
    query.pop("page",None)
    qs=qs.order_by(order,"-pk")
    page = Paginator(qs, 10).get_page(request.GET.get("page"))
    return render(request, "analysis/history.html", {"page": page, "q": q, "state": state,
                                                     "states": AnalysisRecord.STATE_CHOICES,"sort":sort,"day":day,"category":category,"filters":query.urlencode()})


@login_required
def detail(request, pk):
    record = _owned(request, pk)
    return render(request, "analysis/detail.html", {"record": record, "r": record.report or {},
                                                    "stages": AnalysisRecord.STAGES[1:-1]})


@login_required
def loading(request, pk):          # Phase-1 URL kept; the detail page now shows live progress
    return redirect("analysis:detail", pk=pk)


@login_required
@require_GET
def status(request, pk):
    r = _owned(request, pk)
    return JsonResponse({"status": r.status, "stage": r.stage, "stage_label": r.get_stage_display(),
                         "stage_index": r.stage_index, "result_state": r.result_state,
                         "done": not r.is_active, "stage_log": r.stage_log})


@login_required
@require_GET
def video(request, pk):
    allowed = Q(owner=request.user)
    if request.user.has_perm("analysis.verify_media"):
        allowed |= Q(review__reviewer=request.user, review__status="assigned")
    r = get_object_or_404(AnalysisRecord.objects.filter(allowed), pk=pk)
    if not r.video or r.video_deleted_at:
        raise Http404
    try:
        fh = r.video.open("rb")
    except FileNotFoundError as exc:
        raise Http404 from exc
    resp = FileResponse(fh, content_type=mimetypes.guess_type(r.video.name)[0] or "application/octet-stream")
    resp["Cache-Control"] = "private, no-store"
    resp["Content-Disposition"] = "inline"
    return resp


@login_required
@require_POST
def cancel(request, pk):
    r = _owned(request, pk)
    if orchestrator.request_cancel(r):
        messages.info(request, "Cancellation requested.")
    return redirect("analysis:detail", pk=pk)


@login_required
@require_POST
def delete_video(request, pk):
    """Delete the uploaded media but keep the (non-visual) analysis report."""
    r = _owned(request, pk)
    if r.is_active:
        messages.error(request, "Cancel or wait for the analysis before deleting its video.")
    elif r.video:
        r.video.delete(save=False)
        r.video_deleted_at = timezone.now()
        r.save(update_fields=["video", "video_deleted_at", "updated_at"])
        messages.success(request, "Uploaded media deleted. The analysis report was kept.")
    return redirect("analysis:detail", pk=pk)


@login_required
@require_POST
def delete_record(request, pk):
    record = _owned(request, pk)
    if record.is_active:
        orchestrator.request_cancel(record)
    if record.video:
        record.video.delete(save=False)
    record.delete()
    messages.success(request, "Analysis and uploaded file deleted.")
    return redirect("analysis:history")


@login_required
@require_POST
def preferences(request):
    pref, _ = MailPreference.objects.get_or_create(user=request.user)
    pref.enabled = request.POST.get("alerts") == "on"
    pref.save()
    if pref.enabled and (not pref.verified or pref.verified != request.user.email):
        enqueue(request.user, "verify")
        if settings.DEMO_MAIL == "preview":
            messages.info(request,"Open Demo inbox in a few seconds to confirm local previews.")
        else:
            messages.info(request, "Check your account email to confirm alerts.")
    return redirect("analysis:dashboard")


@login_required
def verify(request, token):
    try:
        data = signing.loads(token, salt="mail", max_age=86400)
    except signing.BadSignature:
        raise Http404
    if data != [request.user.pk, request.user.email]:
        raise Http404
    if request.method == "POST":
        MailPreference.objects.filter(user=request.user, enabled=True).update(verified=request.user.email)
        messages.success(request, "Email confirmed.")
        return redirect("analysis:dashboard")
    return render(request, "analysis/verify.html")


@login_required
@permission_required("analysis.verify_media", raise_exception=True)
def reviews(request):
    cases = Review.objects.exclude(record__owner=request.user).filter(
        Q(status="pending") | Q(status="assigned", reviewer=request.user)).select_related("record")
    if request.method == "POST":
        key = request.POST.get("case", "")
        if not key.isdecimal() or len(key) > 18:
            raise Http404
        case = get_object_or_404(cases, pk=int(key))
        transition(request.user, case.pk, request.POST.get("action"), request.POST.get("notes", ""))
        return redirect("analysis:reviews")
    return render(request, "analysis/reviews.html", {"cases": cases, "choices": Review.DECISIONS,
                  "stale": timezone.now() - timedelta(hours=48)})


@login_required
@require_POST
def request_review(request, pk):
    r = _owned(request, pk)
    if r.status != "completed" or r.result_state not in (
            "likely_authentic", "likely_manipulated", "inconclusive"):
        raise Http404
    choice = request.POST.get("choice")
    if choice not in {"Real", "AI-generated", "AI-edited", "Unsure"}:
        return JsonResponse({"error": "Choose a review option."}, status=400)
    # Owner observations never replace the model result or become verified labels.
    r.report["owner_review"] = choice
    r.save(update_fields=["report"])
    messages.success(request, "Your review has been saved.")
    return redirect("analysis:detail", pk=pk)


@login_required
@require_GET
def pdf(request, pk):
    record = _owned(request, pk)
    if record.is_active:
        raise Http404
    with execution("report"):
        content = report_pdf(record)
    response = FileResponse(content, as_attachment=True, filename=f"VeritasAI-{pk}.pdf")
    response["Cache-Control"] = "private, no-store"
    return response


@login_required
@require_GET
def report_json(request, pk):
    record = _owned(request, pk)
    if record.is_active:
        raise Http404
    with execution("report"):
        response = JsonResponse({"id": record.pk, "stored_sha256": record.file_hash,
                                 "state": record.result_state, "report": record.report})
    response["Content-Disposition"] = f'attachment; filename="VeritasAI-{pk}.json"'
    response["Cache-Control"] = "private, no-store"
    return response


@login_required
@require_GET
def demo_inbox(request):
    if settings.DEMO_MAIL != "preview" or settings.EMAIL_BACKEND != "django.core.mail.backends.dummy.EmailBackend":
        raise Http404
    notes=[]
    jobs=Delivery.objects.filter(user=request.user,address=request.user.email).order_by("-pk")[:30]
    for job in jobs:
        payload=cache.get(f"demo-message:{request.user.pk}:{job.pk}")
        if payload and job.status=="previewed":
            subject,body=payload
            prefix=settings.PUBLIC_ORIGIN+"/"
            before,sep,after=body.partition(prefix)
            link=None
            # Link only destinations created by the outbox, never arbitrary filename text.
            if sep and job.event=="verify" and after.startswith("verify/"):
                link="/"+after.strip()
                body=before
            elif job.record_id and job.record.owner_id==request.user.pk:
                from django.urls import reverse
                link=reverse("analysis:detail",args=[job.record_id])
            notes.append(dict(subject=subject,body=body,url=link,job=job))
    return render(request,"analysis/demo_inbox.html",{"notes":notes})


@login_required
@require_POST
def reanalyse(request,pk):
    from django.core.files import File
    source=_owned(request,pk)
    if not source.video or source.video_deleted_at or source.is_active:
        raise Http404
    if upload_quota_exceeded(request.user) or active_analyses(request.user)>=settings.MAX_ACTIVE_ANALYSES:
        messages.error(request,"Wait for the current analysis or upload limit to clear.")
        return redirect("analysis:detail",pk=pk)
    # Copy the already sanitised file. A new independent record keeps both reports
    # valid and deletion of either upload cannot break the other.
    clone=AnalysisRecord(owner=request.user,media_type=source.media_type,container=source.container,
        original_filename=source.original_filename,file_hash=source.file_hash,file_size=source.file_size,
        report={k:source.report[k] for k in ("metadata","video") if k in source.report})
    if clone.media_type=="image":
        clone.report["mode"]="detailed" if settings.VERITAS_MODEL_DIR else "portrait"
    try:
        with source.video.open("rb") as f:
            clone.video.save(source.video.name.split("/")[-1],File(f),save=True)
    except FileNotFoundError:
        raise Http404
    orchestrator.submit(clone)
    return redirect("analysis:detail",pk=clone.pk)
