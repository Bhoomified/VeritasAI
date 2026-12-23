from django.conf import settings
from django.contrib import messages
from django.contrib.auth import login, logout, update_session_auth_hash
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import PasswordChangeForm
from django.contrib.auth.views import LoginView
from django.core.cache import cache
from django.shortcuts import redirect, render
from django.utils import timezone
from django.views.decorators.http import require_POST

from analysis.models import AnalysisRecord
from analysis.agents import start_result_mail

from .forms import ConfirmPasswordForm, RegistrationForm


def register(request):
    if request.user.is_authenticated:
        return redirect("analysis:dashboard")
    form = RegistrationForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        user = form.save()
        login(request, user)
        start_result_mail(user)
        return redirect("analysis:dashboard")
    return render(request, "accounts/register.html", {"form": form})


class ThrottledLoginView(LoginView):
    """Login with a simple failure throttle per client IP + username (cache-based)."""
    template_name = "accounts/login.html"
    redirect_authenticated_user = True

    def _key(self):
        ip = self.request.META.get("REMOTE_ADDR", "")
        user = (self.request.POST.get("username") or "").lower()[:150]
        return f"login-fail:{ip}:{user}"

    def post(self, request, *args, **kwargs):
        if cache.get(self._key(), 0) >= settings.LOGIN_FAILURE_LIMIT:
            form = self.get_form()
            form.add_error(None, "Too many failed sign-in attempts. Please wait 15 minutes and try again.")
            return self.render_to_response(self.get_context_data(form=form), status=429)
        return super().post(request, *args, **kwargs)

    def form_invalid(self, form):
        k = self._key()
        cache.set(k, cache.get(k, 0) + 1, 15 * 60)
        return super().form_invalid(form)

    def form_valid(self, form):
        cache.delete(self._key())
        response = super().form_valid(form)
        start_result_mail(self.request.user)
        return response


@login_required
def account_settings(request):
    pw_form = PasswordChangeForm(request.user, request.POST if request.POST.get("action") == "password" else None)
    if request.method == "POST" and request.POST.get("action") == "password" and pw_form.is_valid():
        update_session_auth_hash(request, pw_form.save())
        messages.success(request, "Password updated.")
        return redirect("accounts:settings")
    qs = AnalysisRecord.objects.filter(owner=request.user)
    return render(request, "accounts/settings.html", {
        "pw_form": pw_form, "delete_form": ConfirmPasswordForm(request.user),
        "n_records": qs.count(), "n_videos": qs.exclude(video="").filter(video_deleted_at__isnull=True).count(),
        "retention_days": settings.VIDEO_RETENTION_DAYS})


@login_required
@require_POST
def delete_all_videos(request):
    n = 0
    for r in AnalysisRecord.objects.filter(owner=request.user, video_deleted_at__isnull=True).exclude(video=""):
        if r.is_active:
            continue
        r.video.delete(save=False)
        r.video_deleted_at = timezone.now()
        r.save(update_fields=["video", "video_deleted_at", "updated_at"])
        n += 1
    messages.success(request, f"Deleted {n} uploaded file(s). Analysis reports were kept.")
    return redirect("accounts:settings")


@login_required
@require_POST
def delete_account(request):
    form = ConfirmPasswordForm(request.user, request.POST)
    if not form.is_valid():
        messages.error(request, "Account not deleted: incorrect password.")
        return redirect("accounts:settings")
    user = request.user
    for r in AnalysisRecord.objects.filter(owner=user):
        if r.video:
            r.video.delete(save=False)
    logout(request)
    user.delete()                      # cascades to every AnalysisRecord
    messages.success(request, "Your account, analyses and uploaded files were permanently deleted.")
    return redirect("analysis:landing")
