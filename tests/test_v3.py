import json, tempfile, zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from django.test import SimpleTestCase, TestCase, override_settings
from django.contrib.auth.models import User
from ml.v3_data import prepare, discover, rgb
from ml.v3 import views, decide, load_bundle
from ml.v3_train import metrics, fit
from ml.inference import ResultState, AnalysisOutcome
from analysis.models import AnalysisRecord
from analysis.provenance import classify
from scripts.install_model_bundle import unpack, install
from tests.test_phase3 import upload


class EvidenceTests(SimpleTestCase):
    def test_unknown_holdout(self):
        rows = [dict(dataset="known", label=k) for k in ("camera", "generated")]
        with self.assertRaisesRegex(ValueError, "Unknown holdout"):
            prepare(rows, holdout=["typo"])

    def test_clip_batches_are_normalized(self):
        import torch
        from ml.v3 import features

        net = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())

        # Use a separate wrapper so the extra visual module never changes B0 forward.
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.b0 = torch.nn.Conv2d(3, 2, 1)
                self.clip_visual = net

            def forward(self, x):
                return self.b0(x).mean((2, 3))

        frames = [np.full((128, 128, 3), v, np.uint8) for v in (0, 255)]
        rows = features(Model(), frames, batch=1)
        for values, _ in rows:
            self.assertEqual(values["whole"].shape, (2,))
            self.assertAlmostEqual(np.linalg.norm(values["clip"]), 1, places=5)
        self.assertLess(rows[0][0]["clip"] @ rows[1][0]["clip"], 0)

    def test_groups(self):
        with tempfile.TemporaryDirectory() as d:
            rng = np.random.default_rng(9)
            for label in ["camera", "generated"]:
                folder = Path(d) / label
                folder.mkdir()
                for i in range(40):
                    Image.fromarray(
                        rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)
                    ).save(folder / f"{i}.png")
            rows = list(discover(d))
            rows[0]["identity"] = rows[1]["identity"] = "original"
            rows[1]["pair"] = rows[2]["pair"] = "edit"
            rows[2]["generator"] = "held"
            rows.append(rows[3].copy())
            split = prepare(rows, holdout=["held"])
            self.assertEqual(len(split), 80)
            self.assertEqual({r["split"] for r in rows[:3]}, {"external"})
            self.assertEqual(
                len({(r["group"], r["split"]) for r in split}),
                len({r["group"] for r in split}),
            )
            with self.assertRaises(ValueError):
                prepare([])
            bad = Path(d) / "broken.png"
            bad.write_bytes(b"bad")
            with self.assertRaises(OSError):
                rgb(bad)

    def test_no_face(self):
        crops, features, info = views(np.zeros((128, 128, 3), np.uint8))
        self.assertEqual(len(crops), 1)
        self.assertTrue(info["poor"])
        self.assertEqual(len(info["patch_residual"]), 9)
        self.assertTrue(all(np.isfinite(a).all() for a in features.values()))
        json.dumps(info, allow_nan=False)

    def test_face_limit(self):
        import cv2

        with (
            patch.object(cv2, "CascadeClassifier", create=True) as detector,
            patch.object(cv2, "data", create=True) as data,
        ):
            data.haarcascades = ""
            detector.return_value.detectMultiScale.return_value = [(0, 0, 48, 48)] * 6
            self.assertEqual(len(views(np.zeros((224, 224, 3), np.uint8))[0]), 5)

    def test_binary_positive_and_quality_abstention(self):
        head = fit([[0], [1], [2], [3]], [0, 0, 1, 1])
        fusion = fit([[0, 0, 1], [0, 1, 1]], [0, 1])
        spec = dict(labels=["camera", "generated"], temperature=1, minimum=0.55)
        result = decide(
            spec,
            dict(branches={"whole": head}, fusion=fusion),
            {"whole": [100]},
            dict(poor=False),
        )
        self.assertEqual(result["category"], "generated")
        self.assertAlmostEqual(sum(result["scores"].values()), 1)
        uncertain = decide(spec, dict(branches={"whole": head}, fusion=fusion),
                           {"whole": [100]}, dict(poor=True))
        self.assertEqual(uncertain["category"], "inconclusive")
        m = metrics(np.array([0, 1]), np.array([[0.9, 0.1], [0.1, 0.9]]))
        self.assertAlmostEqual(m["ece"], 0.1)
        self.assertEqual(m["roc_auc"], 1)

    def test_archive(self):
        with tempfile.TemporaryDirectory() as d:
            z = Path(d) / "x.zip"
            with zipfile.ZipFile(z, "w") as f:
                f.writestr("../bad", "x")
            with self.assertRaises(ValueError):
                unpack(z, Path(d))
            with self.assertRaises(ValueError):
                install(Path(d) / "models", z, "incorrect")
            (Path(d) / "checksums.json").write_text("{}")
            with self.assertRaises(ValueError):
                load_bundle(d)

    def test_provenance(self):
        self.assertIn(
            "generation",
            classify(
                [
                    dict(
                        action="c2pa.created",
                        digitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
                    )
                ]
            ),
        )
        self.assertNotIn("generation", classify([]))


@override_settings(
    ANALYSIS_ASYNC=False,
    VERITAS_MODEL_DIR="absent",
    EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend",
)
class WorkflowTests(TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.enterContext(override_settings(MEDIA_ROOT=d.name))
        self.client.force_login(User.objects.create_user("tester"))

    def test_unavailable(self):
        self.client.post("/upload/", {"video": upload()})
        r = AnalysisRecord.objects.get()
        self.assertEqual(r.result_state, "model_unavailable")
        self.assertFalse(r.report["metadata"]["exif"])

    def test_conflict(self):
        ev = dict(
            category="edited",
            reasons=[],
            scores={"camera": 0.05, "generated": 0.05, "edited": 0.9},
            scope=["fixture"],
            votes={"whole": "edited"},
            cutoff=0.7,
            high_frequency=0.1,
            residual_sd=1,
            blur=20,
            patch_residual=[1] * 9,
        )
        outcome = AnalysisOutcome(
            ResultState.LIKELY_MANIPULATED,
            "Likely AI-edited",
            evaluation={"forensics": ev},
        )
        with (
            patch("analysis.multievidence.analyse", return_value=outcome),
            patch(
                "analysis.provenance.inspect_credentials",
                return_value="Trusted capture assertion",
            ),
        ):
            self.client.post("/upload/", {"video": upload()})
        r = AnalysisRecord.objects.get()
        self.assertEqual(r.result_state, "inconclusive")
        self.assertContains(
            self.client.get(f"/analysis/{r.pk}/"),
            "Provenance and visual evidence disagree",
        )
        self.assertTrue(
            b"".join(
                self.client.get(f"/analysis/{r.pk}/report.pdf").streaming_content
            ).startswith(b"%PDF")
        )

    def test_json_privacy(self):
        self.client.post("/upload/", {"video": upload()})
        r = AnalysisRecord.objects.get()
        url = f"/analysis/{r.pk}/report.json"
        response = self.client.get(url)
        self.assertEqual(response.json()["state"], "model_unavailable")
        self.assertNotIn("face.png", response.content.decode())
        self.client.force_login(User.objects.create_user("outsider"))
        self.assertEqual(self.client.get(url).status_code, 404)
