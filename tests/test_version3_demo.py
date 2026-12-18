"""Regression coverage without private weights, external email or network access."""

import tempfile
from pathlib import Path
from unittest.mock import patch
from io import BytesIO

import numpy as np
from PIL import Image
from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.management import call_command
from django.test import TestCase, override_settings

from analysis.models import AnalysisRecord, Delivery, MailPreference
from analysis.security import clean_image
from ml import meso
from ml.v3 import patches, component, stack
from ml.v3_data import discover, rgb
from tests.test_phase3 import upload


@override_settings(
    ANALYSIS_ASYNC=False,
    MODEL_CHECKPOINT_PATH="",
    IMAGE_CHECKPOINT_PATH="",
    VERITAS_MODEL_DIR="",
)
class DemoTests(TestCase):
    def setUp(self):
        self.owner = User.objects.create_user("owner", "test@example.org")
        self.other = User.objects.create_user("other", "other@example.org")
        self.client.force_login(self.owner)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.enterContext(override_settings(MEDIA_ROOT=self.tmp.name))

    @override_settings(
        DEMO_MAIL="preview",
        EMAIL_BACKEND="django.core.mail.backends.dummy.EmailBackend",
    )
    def test_inbox_is_private(self):
        self.client.post("/alerts/", {"alerts": "on"})
        call_command("process_outbox")
        self.assertEqual(Delivery.objects.get().status, "previewed")
        response = self.client.get("/demo-inbox/")
        self.assertContains(response, "Confirm alerts")
        link = response.context["notes"][0]["url"]
        self.client.force_login(self.other)
        self.assertNotContains(self.client.get("/demo-inbox/"), "Confirm alerts")
        self.assertEqual(self.client.get(link).status_code, 404)
        self.client.force_login(self.owner)
        self.client.post(link)
        self.assertEqual(MailPreference.objects.get().verified, self.owner.email)
        self.client.post("/upload/", {"video": upload()})
        call_command("process_outbox")
        self.assertContains(self.client.get("/demo-inbox/"), "Model Unavailable")
        with override_settings(DEMO_MAIL="gmail"):
            self.assertEqual(self.client.get("/demo-inbox/").status_code, 404)

    @override_settings(
        DEMO_MAIL="gmail", EMAIL_BACKEND="django.core.mail.backends.smtp.EmailBackend"
    )
    def test_smtp_handoff(self):
        self.client.post("/alerts/", {"alerts": "on"})
        with patch(
            "django.core.mail.backends.smtp.EmailBackend.send_messages", return_value=1
        ) as send:
            call_command("process_outbox")
        job = Delivery.objects.get()
        self.assertEqual(job.status, "sent")
        msg = send.call_args.args[0][0]
        self.assertEqual(msg.to, [self.owner.email])
        self.assertIn("/verify/", msg.body)

    def test_reanalysis_ownership_and_delete(self):
        self.client.post("/upload/", {"video": upload()})
        r = AnalysisRecord.objects.get()
        path = f"/analysis/{r.pk}/"
        self.client.force_login(self.other)
        self.assertEqual(self.client.post(path + "reanalyse/").status_code, 404)
        self.assertEqual(self.client.get(path + "view/patches/").status_code, 404)
        self.client.force_login(self.owner)
        self.assertEqual(self.client.post(path + "reanalyse/").status_code, 302)
        second = AnalysisRecord.objects.latest("pk")
        self.assertNotEqual(r.video.name, second.video.name)
        self.client.post(path + "delete-video/")
        self.assertTrue(Path(second.video.path).exists())
        self.assertEqual(self.client.post(path + "reanalyse/").status_code, 404)
        self.assertEqual(
            self.client.get("/history/?sort=oldest&day=bad").status_code, 200
        )

    def test_lossless_inference_pixels(self):
        raw = BytesIO()
        Image.fromarray(
            np.random.default_rng(8).integers(0, 256, (150, 200, 3), dtype=np.uint8)
        ).save(raw, "JPEG", quality=72)
        f = SimpleUploadedFile("test.jpg", raw.getvalue(), content_type="image/jpeg")
        cleaned = clean_image(f, "JPEG", lossless=True)
        np.testing.assert_array_equal(rgb(BytesIO(raw.getvalue())), rgb(cleaned))

    def test_optional_modality_and_bounds(self):
        self.assertIsNone(component({"face": {}}, {}, 2)["face"])
        np.testing.assert_array_equal(
            stack({"whole": np.zeros(2), "face": None}), [0, 0, 1, 0, 0, 0]
        )
        windows = patches(423, 301, limit=11)
        self.assertEqual(len(windows), 11)
        for x, y, w, h in windows:
            self.assertLessEqual(x + w, 423)
            self.assertLessEqual(y + h, 301)
        self.assertEqual(patches(40, 40), [(0, 0, 40, 40)])
        with self.assertRaises(ValueError):
            meso.verified(b"wrong weights")

    def test_custom_data(self):
        root = Path(self.tmp.name)
        for folder in (
            "real/studio",
            "ai_generated/flux",
            "ai_edited/clothing",
            "masks/real",
        ):
            p = root / folder
            p.mkdir(parents=True)
            (p / "x.jpg").touch()
        rows = list(discover(root))
        self.assertEqual(
            sorted(r["label"] for r in rows), ["camera", "edited", "generated"]
        )
        self.assertIn("flux", [r["generator"] for r in rows])
