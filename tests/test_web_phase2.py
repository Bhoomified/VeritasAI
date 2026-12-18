"""Web layer: upload security, ownership isolation, orchestrator state machine, privacy controls,
throttling, security headers and template rendering. No trained model is involved: the orchestrator
is driven either with no checkpoint (-> Model Unavailable) or with a mocked AnalysisOutcome."""
import re
import shutil
import tempfile
from pathlib import Path
from unittest import mock

from django.contrib.auth.models import User
from django.core.cache import cache
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings

from analysis import orchestrator
from analysis.models import AnalysisRecord
from analysis.security import sniff_container
from ml.fixtures import make_video
from ml.inference import AnalysisOutcome, ResultState

PW = "a-Safe-password-123"
TMP = tempfile.mkdtemp(prefix="veritas-media-")


def mp4_bytes():
    d = Path(tempfile.mkdtemp())
    try:
        return make_video(d / "v.mp4", frames=10).read_bytes()
    finally:
        shutil.rmtree(d, ignore_errors=True)


def outcome(state, p=0.9, calibrated=True):
    return AnalysisOutcome(state, "msg", p, calibrated, 0.5, 0.1, abs(p - 0.5), model_version="veritas-test",
                           approach="C", detector="yunet",
                           face={"face_ratio": 1.0, "usable_frames": 2, "multi_face_frames": 0},
                           streams={"gates": {"appearance": .5, "motion": .3, "frequency": .2},
                                    "stream_scores": {"appearance": .7, "motion": .6, "frequency": .4}, "note": "n"},
                           timeline=[{"frame_index": 0, "face": True, "attention": .6},
                                     {"frame_index": 5, "face": False, "attention": .4}],
                           timings_ms={"model_ms": 12.0, "total_ms": 90.0},
                           video={"width": 64, "height": 64, "duration": 1.0})


@override_settings(MEDIA_ROOT=TMP, ANALYSIS_ASYNC=False, MODEL_CHECKPOINT_PATH="", UPLOADS_PER_HOUR=20,
                   MAX_ACTIVE_ANALYSES=1)
class WebPhase2Tests(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.video = mp4_bytes()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(TMP, ignore_errors=True)
        super().tearDownClass()

    def setUp(self):
        cache.clear()
        self.alice = User.objects.create_user("alice", "alice@example.com", PW)
        self.bob = User.objects.create_user("bob", "bob@example.com", PW)
        self.client.login(username="alice", password=PW)

    def upload(self, name="clip.mp4", data=None, xhr=False):
        f = SimpleUploadedFile(name, self.video if data is None else data, content_type="video/mp4")
        extra = {"HTTP_X_REQUESTED_WITH": "XMLHttpRequest"} if xhr else {}
        return self.client.post("/upload/", {"video": f}, **extra)

    def record(self, owner=None, **kw):
        kw.setdefault("status", "completed")
        return AnalysisRecord.objects.create(owner=owner or self.alice, original_filename="x.mp4",
                                             file_hash="a" * 64, **kw)

    # ---------------- upload validation
    def test_magic_bytes(self):
        self.assertEqual(sniff_container(self.video[:64]), "mp4")
        self.assertEqual(sniff_container(b"RIFF\0\0\0\0AVI LIST"), "avi")
        self.assertEqual(sniff_container(b"\x1a\x45\xdf\xa3" + b"\0" * 20 + b"webm"), "webm")
        self.assertIsNone(sniff_container(b"<html><script>alert(1)</script>"))

    def test_renamed_non_video_is_rejected(self):
        r = self.upload("evil.mp4", b"<?php system($_GET['c']); ?>" * 100, xhr=True)
        self.assertEqual(r.status_code, 400)
        self.assertFalse(r.json()["ok"])
        self.assertEqual(AnalysisRecord.objects.count(), 0)

    def test_wrong_extension_and_tiny_file_rejected(self):
        self.assertEqual(self.upload("clip.exe", xhr=True).status_code, 400)
        self.assertEqual(self.upload("clip.mp4", b"\0\0\0\x18ftypmp42", xhr=True).status_code, 400)
        self.assertEqual(AnalysisRecord.objects.count(), 0)

    @override_settings(MAX_UPLOAD_SIZE_MB=0)
    def test_oversize_rejected(self):
        self.assertEqual(self.upload(xhr=True).status_code, 400)

    def test_upload_runs_pipeline_without_model(self):
        """End to end with a real file and no checkpoint: honest 'Model Unavailable', never a verdict."""
        r = self.upload(xhr=True)
        self.assertEqual(r.status_code, 200)
        rec = AnalysisRecord.objects.get()
        self.assertEqual(r.json()["redirect"], f"/analysis/{rec.pk}/")
        self.assertEqual(rec.result_state, "model_unavailable")
        self.assertEqual(rec.prediction, "")
        self.assertIsNone(rec.confidence)
        self.assertEqual(rec.container, "mp4")
        self.assertEqual(len(rec.file_hash), 64)
        self.assertNotIn("clip", Path(rec.video.name).name)          # stored under a random name
        self.assertIn(str(self.alice.pk), rec.video.name)
        page = self.client.get(f"/analysis/{rec.pk}/")
        self.assertContains(page, "Model Unavailable")
        self.assertContains(page, "160×120")
        self.assertContains(page, "0.8 s")
        self.assertNotContains(page, "Likely Manipulated")

    def test_rate_limit_and_concurrency(self):
        with override_settings(UPLOADS_PER_HOUR=1):
            self.record()
            self.assertEqual(self.upload(xhr=True).status_code, 400)
        AnalysisRecord.objects.all().delete()
        self.record(status="processing")
        r = self.upload(xhr=True)
        self.assertEqual(r.status_code, 400)
        self.assertIn("in progress", " ".join(r.json()["errors"]))

    # ---------------- isolation
    def test_other_users_records_are_invisible(self):
        rec = self.record(owner=self.bob)
        for url in (f"/analysis/{rec.pk}/", f"/analysis/{rec.pk}/status/", f"/analysis/{rec.pk}/video/"):
            self.assertEqual(self.client.get(url).status_code, 404, url)
        for url in (f"/analysis/{rec.pk}/cancel/", f"/analysis/{rec.pk}/delete-video/", f"/analysis/{rec.pk}/delete/"):
            self.assertEqual(self.client.post(url).status_code, 404, url)
        self.assertTrue(AnalysisRecord.objects.filter(pk=rec.pk).exists())
        self.assertNotContains(self.client.get("/history/"), "x.mp4")

    def test_media_is_not_publicly_routed(self):
        self.upload(xhr=True)
        rec = AnalysisRecord.objects.get()
        self.assertEqual(self.client.get("/media/" + rec.video.name).status_code, 404)
        r = self.client.get(f"/analysis/{rec.pk}/video/")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r["Cache-Control"], "private, no-store")
        r.close()
        self.client.logout()
        self.assertEqual(self.client.get(f"/analysis/{rec.pk}/video/").status_code, 302)

    def test_state_changing_endpoints_require_post(self):
        rec = self.record()
        for url in (f"/analysis/{rec.pk}/cancel/", f"/analysis/{rec.pk}/delete/", "/accounts/logout/"):
            self.assertEqual(self.client.get(url).status_code, 405, url)

    # ---------------- orchestrator
    def run_with(self, out=None, exc=None):
        self.upload_record = AnalysisRecord.objects.create(owner=self.alice, original_filename="x.mp4", file_hash="b" * 64,
                                                           video="uploads/none.mp4")
        target = "analysis.orchestrator.analyse_video"
        with mock.patch(target, side_effect=exc) if exc else mock.patch(target, return_value=out):
            orchestrator.run(self.upload_record.pk)
        return AnalysisRecord.objects.get(pk=self.upload_record.pk)

    def test_calibrated_decision_has_confidence(self):
        rec = self.run_with(outcome(ResultState.LIKELY_MANIPULATED, 0.9))
        self.assertEqual((rec.status, rec.result_state, rec.prediction), ("completed", "likely_manipulated", "FAKE"))
        self.assertAlmostEqual(rec.confidence, 0.9)
        self.assertEqual(rec.report["limitations"], orchestrator.LIMITATIONS)
        page = self.client.get(f"/analysis/{rec.pk}/")
        self.assertContains(page, "Likely Manipulated")
        self.assertContains(page, "Calibrated probability")
        self.assertContains(page, 'data-flex="0.5000"')                 # gate weights rendered

    def test_uncalibrated_score_has_no_confidence(self):
        rec = self.run_with(outcome(ResultState.LIKELY_AUTHENTIC, 0.1, calibrated=False))
        self.assertIsNone(rec.confidence)
        self.assertContains(self.client.get(f"/analysis/{rec.pk}/"), "Uncalibrated model score")

    def test_inconclusive_has_no_prediction(self):
        rec = self.run_with(outcome(ResultState.INCONCLUSIVE, 0.52))
        self.assertEqual((rec.prediction, rec.confidence), ("", None))

    def test_failure_is_generic(self):
        rec = self.run_with(exc=RuntimeError("secret path /etc/x"))
        self.assertEqual((rec.status, rec.result_state), ("failed", "analysis_failed"))
        self.assertNotIn("/etc/x", rec.error_details)
        self.assertNotContains(self.client.get(f"/analysis/{rec.pk}/"), "/etc/x")

    def test_cancel_queued(self):
        rec = self.record(status="queued")
        self.client.post(f"/analysis/{rec.pk}/cancel/")
        rec.refresh_from_db()
        self.assertEqual(rec.status, "cancelled")
        orchestrator.run(rec.pk)                                         # a cancelled job never starts
        rec.refresh_from_db()
        self.assertEqual(rec.status, "cancelled")

    def test_status_json(self):
        rec = self.record(status="processing", stage="extracting_faces")
        d = self.client.get(f"/analysis/{rec.pk}/status/").json()
        self.assertFalse(d["done"])
        self.assertEqual(d["stage"], "extracting_faces")
        self.assertContains(self.client.get(f"/analysis/{rec.pk}/"), "data-status-url")

    # ---------------- privacy controls
    def test_delete_video_keeps_report(self):
        self.upload(xhr=True)
        rec = AnalysisRecord.objects.get()
        path = Path(rec.video.path)
        self.assertTrue(path.exists())
        self.client.post(f"/analysis/{rec.pk}/delete-video/")
        rec.refresh_from_db()
        self.assertFalse(path.exists())
        self.assertIsNotNone(rec.video_deleted_at)
        self.assertEqual(self.client.get(f"/analysis/{rec.pk}/video/").status_code, 404)

    def test_delete_record_removes_file(self):
        self.upload(xhr=True)
        rec = AnalysisRecord.objects.get()
        path = Path(rec.video.path)
        self.client.post(f"/analysis/{rec.pk}/delete/")
        self.assertFalse(path.exists())
        self.assertFalse(AnalysisRecord.objects.exists())

    def test_delete_account_requires_password_and_cascades(self):
        self.upload(xhr=True)
        path = Path(AnalysisRecord.objects.get().video.path)
        self.client.post("/accounts/settings/delete-account/", {"password": "wrong"})
        self.assertTrue(User.objects.filter(username="alice").exists())
        self.client.post("/accounts/settings/delete-account/", {"password": PW})
        self.assertFalse(User.objects.filter(username="alice").exists())
        self.assertFalse(AnalysisRecord.objects.exists())
        self.assertFalse(path.exists())

    # ---------------- auth
    @override_settings(LOGIN_FAILURE_LIMIT=3)
    def test_login_throttle(self):
        self.client.logout()
        for _ in range(3):
            self.assertEqual(self.client.post("/accounts/login/", {"username": "alice", "password": "x"}).status_code, 200)
        r = self.client.post("/accounts/login/", {"username": "alice", "password": PW})
        self.assertEqual(r.status_code, 429)

    def test_registration_rejects_duplicate_email(self):
        self.client.logout()
        r = self.client.post("/accounts/register/", {"username": "carol", "email": "ALICE@example.com",
                                                      "password1": PW, "password2": PW})
        self.assertEqual(r.status_code, 200)
        self.assertFalse(User.objects.filter(username="carol").exists())

    # ---------------- headers & templates
    def test_security_headers(self):
        r = self.client.get("/")
        self.assertIn("script-src 'self'", r["Content-Security-Policy"])
        self.assertIn("frame-ancestors 'none'", r["Content-Security-Policy"])
        self.assertEqual(r["X-Frame-Options"], "DENY")
        self.assertEqual(r["X-Content-Type-Options"], "nosniff")

    def test_all_pages_render_without_inline_code(self):
        done = self.run_with(outcome(ResultState.LIKELY_MANIPULATED))
        active = self.record(status="processing", stage="running_model")
        pages = ["/", "/research/", "/dashboard/", "/upload/", "/history/", "/history/?q=x&state=inconclusive",
                 f"/analysis/{done.pk}/", f"/analysis/{active.pk}/", "/accounts/settings/"]
        for url in pages:
            r = self.client.get(url)
            self.assertEqual(r.status_code, 200, url)
            html = r.content.decode()
            self.assertNotRegex(html, r"\sstyle=", url)                          # CSP: no inline styles
            self.assertNotRegex(html, r"<script(?![^>]*\ssrc=)", url)            # CSP: no inline scripts
            self.assertNotRegex(html, r"\son[a-z]+=", url)                       # no inline handlers
        self.client.logout()
        for url in ("/accounts/login/", "/accounts/register/"):
            self.assertEqual(self.client.get(url).status_code, 200, url)
        from analysis import model_registry
        with tempfile.TemporaryDirectory() as empty, mock.patch.object(model_registry, "RESULTS_DIR", Path(empty)):
            model_registry._research.cache_clear()                       # no measured accuracy -> "Pending"
            self.assertTrue(re.search(r"Pending|No benchmark accuracy", self.client.get("/research/").content.decode()))
        model_registry._research.cache_clear()
