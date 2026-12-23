from io import BytesIO
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from django.contrib.auth.models import Permission, User
from django.core import mail
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.management import call_command
from django.test import TestCase, override_settings
from django.utils import timezone
from PIL import Image

from analysis.agents import activity, enqueue, escalate
from analysis.models import AgentRun, AnalysisRecord, Delivery, MailPreference, Review, ReviewEvent
from ml.image import analyse_image
from ml.inference import AnalysisOutcome, ResultState, decide


def upload(fmt="PNG"):
    buf = BytesIO()
    Image.new("RGB", (80, 64)).save(buf, fmt)
    return SimpleUploadedFile("face." + fmt.lower(), buf.getvalue(), "image/" + fmt.lower())


@override_settings(ANALYSIS_ASYNC=False, IMAGE_CHECKPOINT_PATH="", DISABLED_AGENTS=[],
                   EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend")
class MultimediaTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.enterContext(override_settings(MEDIA_ROOT=folder.name))
        self.owner = User.objects.create_user("owner", "owner@example.org")
        self.other = User.objects.create_user("other")
        self.client.force_login(self.owner)

    def submit(self, f, code=200):
        res = self.client.post("/upload/", {"video": f}, HTTP_X_REQUESTED_WITH="XMLHttpRequest")
        self.assertEqual(res.status_code, code, res.content)

    @override_settings(MODEL_CHECKPOINT_PATH="", IMAGE_CHECKPOINT_PATH=__file__)
    def test_portrait_only_status(self):
        ck = dict(model_version="portrait-test", detector="haar",
                  calibration=dict(threshold=.48, band=.23), metrics={"test": {"roc_auc": .92}})
        with patch("ml.image.load_image_model", return_value=(None, ck)), patch("ml.image.image_cropper"):
            self.assertContains(self.client.get("/"), "Portrait detector online")
            self.assertContains(self.client.get("/dashboard/"), "portrait-test")
            self.assertContains(self.client.get("/upload/"), "Portrait detector ready")
            self.assertContains(self.client.get("/research/"), "0.9200")
        with override_settings(IMAGE_CHECKPOINT_PATH=""):
            self.assertContains(self.client.get("/upload/"), "Model Unavailable")

    def test_images_and_report_privacy(self):
        for fmt in ["PNG", "JPEG"]:
            self.submit(upload(fmt))
            r = AnalysisRecord.objects.latest("pk")
            self.assertEqual((r.media_type, r.result_state), ("image", "model_unavailable"))
            self.assertIsNone(r.probability_fake)
            self.assertContains(self.client.get(f"/analysis/{r.pk}/"), "Uploaded image")
        url = f"/analysis/{r.pk}/report.pdf"
        self.assertTrue(b"".join(self.client.get(url).streaming_content).startswith(b"%PDF-"))
        self.client.force_login(self.other)
        self.assertEqual(self.client.get(url).status_code, 404)
        self.assertEqual(self.client.get(f"/analysis/{r.pk}/video/").status_code, 404)
        self.assertEqual(AgentRun.objects.filter(agent="report").count(), 1)

    def test_malformed(self):
        self.submit(SimpleUploadedFile("x.jpg", upload().read(), "image/jpeg"), 400)
        self.submit(SimpleUploadedFile("x.png", upload().read()[:50], "image/png"), 400)
        self.submit(SimpleUploadedFile("x.png", upload().read(), "text/plain"), 400)
        self.submit(SimpleUploadedFile("x.mp4", b"0000ftypmp42" + bytes(2000), "video/mp4"), 400)
        with self.settings(MAX_IMAGE_PIXELS=32):
            self.submit(upload(), 400)
        self.assertFalse(AnalysisRecord.objects.exists())

    def uncertain(self):
        pref = MailPreference.objects.create(user=self.owner, enabled=True, verified=self.owner.email)
        with patch("analysis.orchestrator.analyse_image", return_value=AnalysisOutcome(
                ResultState.INCONCLUSIVE, "Uncertain", 0.51, True, 0.5, 0.1)):
            self.submit(upload())
        r = AnalysisRecord.objects.get()
        self.assertAlmostEqual(r.report["probability_real"], .49)
        self.assertContains(self.client.get(f"/analysis/{r.pk}/"), "49.0%")
        return r

    def test_independent_review(self):
        r = self.uncertain()
        case = escalate(r)
        self.assertEqual(Review.objects.count(), 1)
        data = {"case": case.pk, "action": "assigned"}
        self.assertEqual(self.client.post("/reviews/", data).status_code, 403)
        perm = Permission.objects.get(codename="verify_media")
        self.owner.user_permissions.add(perm)
        self.assertEqual(self.client.post("/reviews/", data).status_code, 404)
        self.other.user_permissions.add(perm)
        self.client.force_login(self.other)
        self.assertContains(self.client.get("/reviews/"), "Claim review")
        url = f"/analysis/{r.pk}/video/"
        self.assertEqual(self.client.get(url).status_code, 404)
        self.assertEqual(self.client.post("/reviews/", data).status_code, 302)
        self.assertEqual(self.client.get(url).status_code, 200)
        data.update(action="uncertain", notes="Occluded")
        self.assertEqual(self.client.post("/reviews/", data).status_code, 302)
        self.assertEqual(self.client.get(url).status_code, 404)
        self.assertEqual(self.client.post("/reviews/", data).status_code, 404)
        r.refresh_from_db()
        self.assertEqual((r.result_state, r.probability_fake), ("inconclusive", .51))
        self.assertEqual(list(ReviewEvent.objects.order_by("pk").values_list("action", flat=True)),
                         ["pending", "assigned", "uncertain"])
        with self.assertRaises(ValueError):
            ReviewEvent.objects.first().save()
        self.assertEqual(Delivery.objects.count(), 2)

    def test_retry_and_idempotency(self):
        r = self.uncertain()
        enqueue(self.owner, "inconclusive", r)
        with patch("django.core.mail.EmailMessage.send", side_effect=OSError):
            call_command("process_outbox")
        job = Delivery.objects.get()
        self.assertEqual((job.status, job.attempts), ("pending", 1))
        job.due = timezone.now()
        job.save()
        call_command("process_outbox")
        call_command("process_outbox")
        self.assertEqual(len(mail.outbox), 1)
        self.assertFalse(mail.outbox[0].attachments)
        self.assertIn("not definitive proof", mail.outbox[0].body)
        self.assertEqual(AgentRun.objects.filter(error="OSError").count(), 1)

    def test_verification(self):
        self.client.post("/alerts/", {"alerts": "on"})
        call_command("process_outbox")
        url = mail.outbox[0].body.split("8000")[-1]
        self.assertContains(self.client.get(url), "Confirm email")
        self.client.post(url)
        self.assertEqual(MailPreference.objects.get().verified, self.owner.email)
        self.client.post("/alerts/")
        self.submit(upload())
        self.assertEqual(Delivery.objects.count(), 1)

    @override_settings(DISABLED_AGENTS=["notification", "review"])
    def test_disabled(self):
        call_command("process_outbox")
        self.assertFalse(AgentRun.objects.exists())
        self.assertEqual(sum(a["enabled"] for a in activity()), 2)

    def test_policy(self):
        self.assertEqual(decide(.5, .5, .125, 1), ResultState.INCONCLUSIVE)
        self.assertEqual(decide(.625, .5, .125, 1), ResultState.LIKELY_MANIPULATED)
        with self.assertRaises(ValueError):
            decide(float("nan"), .5, .1, 1)

    def test_image_inference(self):
        ck = dict(model_version="test", detector="haar", calibration=dict(
            method="platt", a=1, b=0, threshold=.5, band=.1))
        with patch("ml.image.load_image_model", return_value=(lambda x: torch.zeros(1), ck)), \
             patch("ml.image.FaceCropper") as crop, patch("ml.image.face_tensor") as face:
            crop.return_value.kind = "haar"
            face.return_value = None
            self.assertEqual(analyse_image("", __file__, str).state, ResultState.INSUFFICIENT_FACES)
            face.return_value = torch.zeros(3, 224, 224)
            self.assertEqual(crop.call_args.kwargs["config"].detector, "haar")
            outcome = analyse_image("", __file__, str)
            self.assertEqual((outcome.state, outcome.probability_fake), (ResultState.INCONCLUSIVE, .5))

    def test_bulk_audit_mutation_blocked(self):
        from django.db import IntegrityError, connection, transaction
        if connection.vendor == "sqlite":
            escalate(self.uncertain())
            with self.assertRaises(IntegrityError), transaction.atomic():
                ReviewEvent.objects.update(action="altered")
            with self.assertRaises(IntegrityError), transaction.atomic():
                ReviewEvent.objects.all().delete()

    def test_bad_checkpoint(self):
        from ml.image import load_image_model
        from pathlib import Path
        with TemporaryDirectory() as directory:
            path = Path(directory) / "example.pt"
            torch.save({"format": "veritas-image-v1", "synthetic_fixture": True, "calibration": {}}, path)
            with self.assertRaises(ValueError):
                load_image_model(path)

    def test_stale_assignment_reopens(self):
        from datetime import timedelta
        from analysis.agents import sweep
        r = self.uncertain()
        escalate(r)
        Review.objects.update(reviewer=self.other, status="assigned", updated=timezone.now()-timedelta(days=3))
        sweep()
        self.assertEqual(Review.objects.get(record=r).status, "pending")
        self.assertTrue(ReviewEvent.objects.filter(action="expired").exists())

    def test_uploader_review_is_private_and_keeps_prediction(self):
        record = self.uncertain()
        url = f"/analysis/{record.pk}/review/"
        self.assertEqual(self.client.post(url, {"choice": "Real"}).status_code, 302)
        record.refresh_from_db()
        self.assertEqual(record.report["owner_review"], "Real")
        self.assertEqual(record.result_state, "inconclusive")
        call_command("process_outbox")
        self.assertFalse(Review.objects.exists())
        self.assertEqual(Delivery.objects.get().event, "inconclusive")
        self.assertContains(self.client.get(f"/analysis/{record.pk}/"), "You chose")
        self.client.force_login(self.other)
        self.assertEqual(self.client.post(url, {"choice": "Unsure"}).status_code, 404)

    def test_login_enables_confirmation_and_respects_optout(self):
        self.owner.set_password("test-pass")
        self.owner.save()
        self.client.logout()
        credentials = {"username": self.owner.username, "password": "test-pass"}
        self.client.post("/accounts/login/", credentials)
        self.assertTrue(MailPreference.objects.get().enabled)
        self.assertEqual(Delivery.objects.get().event, "verify")
        self.client.post("/alerts/")
        self.client.logout()
        self.client.post("/accounts/login/", credentials)
        self.assertFalse(MailPreference.objects.get().enabled)

    @override_settings(VERITAS_MODEL_DIR="test")
    def test_single_mode_and_size_limit(self):
        from analysis.forms import VideoUploadForm
        self.assertNotContains(self.client.get("/upload/"), "analysis-mode")
        for size in (100,101):
            f = upload()
            f.size = size * 1024**2
            form = VideoUploadForm({"mode": "portrait"}, {"video": f})
            self.assertEqual(form.is_valid(), size == 100)
            if size == 100:
                self.assertEqual(form.instance.report["mode"], "detailed")
