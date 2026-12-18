"""Phase 2 ML tests. All data here is SYNTHETIC (ml.fixtures) – these tests verify code paths,
shapes, protocol rules and safety behaviour, never detection accuracy."""
import json
import os
import tempfile
from pathlib import Path
from unittest import mock, skipUnless

import numpy as np
import torch
from django.test import SimpleTestCase

os.environ.setdefault("VERITAS_OFFLINE", "1")

from ml import datasets as D
from ml import evaluation as E
from ml.faces import (FaceCropper, FaceTrack, PreprocessConfig, detector_available, extract_face_track, freq_features,
                      jpeg_roundtrip)
from ml.fixtures import make_feature_cache, make_video
from ml.inference import ResultState, analyse_video, decide, load_checkpoint
from ml.nets import FusionHead, build_any_head, motion_features


class EvaluationTests(SimpleTestCase):
    def test_report_perfect_and_confusion(self):
        y = [0, 0, 1, 1]
        r = E.classification_report(y, [0.1, 0.2, 0.8, 0.9], 0.5)
        self.assertEqual(r["confusion"], {"tn": 2, "fp": 0, "fn": 0, "tp": 2})
        self.assertEqual(r["roc_auc"], 1.0)
        self.assertEqual(r["specificity"], 1.0)
        self.assertEqual(r["eer"], 0.0)

    def test_single_class_is_nan_not_crash(self):
        r = E.classification_report([1, 1, 1], [0.2, 0.7, 0.9])
        self.assertTrue(np.isnan(r["roc_auc"]))

    def test_ece_zero_for_perfect_calibration_bins(self):
        y = np.array([0] * 50 + [1] * 50)
        p = np.array([0.0] * 50 + [1.0] * 50)
        self.assertAlmostEqual(E.expected_calibration_error(y, p), 0.0)

    def test_temperature_and_platt_reduce_nll(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 2000)
        z = (y * 2 - 1) * 1.0 + rng.normal(0, 1, 2000)
        overconf = 5 * z + 2.0                          # mis-scaled and shifted logits
        T = E.fit_temperature(overconf, y)
        self.assertGreater(T, 2.0)
        a, b = E.fit_platt(overconf, y)
        nll = lambda p: -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
        raw = nll(E.sigmoid(overconf))
        self.assertLess(nll(E.sigmoid(overconf / T)), raw)
        self.assertLess(nll(E.apply_calibration(overconf, {"method": "platt", "a": a, "b": b})), nll(E.sigmoid(overconf / T)) + 1e-6)

    def test_abstention_trades_coverage_for_risk(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 1000)
        p = np.clip(0.5 + (y - 0.5) * rng.uniform(0, 1, 1000), 0, 1)
        full = E.AbstentionPolicy(0.5, 0.0).evaluate(y, p)
        sel = E.AbstentionPolicy(0.5, 0.2).evaluate(y, p)
        self.assertEqual(full["coverage"], 1.0)
        self.assertLess(sel["coverage"], 1.0)
        self.assertLessEqual(sel["selective_risk"], full["selective_risk"])
        band = E.fit_abstention_band(y, p, 0.5, target_risk=0.05)
        self.assertLessEqual(E.AbstentionPolicy(0.5, band).evaluate(y, p)["selective_risk"], 0.05 + 1e-9)

    def test_risk_coverage_monotone_keys(self):
        rc = E.risk_coverage([0, 1, 0, 1], [0.1, 0.9, 0.6, 0.4])
        self.assertIn("aurc", rc)
        self.assertLessEqual(rc["risk@0.50"], rc["risk@1.00"])


class DecisionPolicyTests(SimpleTestCase):
    @mock.patch.dict(os.environ, {"IMAGE_REVIEW_BAND": "0.03", "VIDEO_REVIEW_BAND": ""})
    def test_review_band_override(self):
        from ml.inference import review_band
        width = review_band("IMAGE", 0.23)
        self.assertEqual(width, 0.03)
        self.assertEqual(review_band("VIDEO", 0.10), 0.10)
        self.assertEqual(decide(0.50, 0.487255, width, 1), ResultState.INCONCLUSIVE)
        self.assertEqual(decide(0.52, 0.487255, width, 1), ResultState.LIKELY_MANIPULATED)
        self.assertEqual(decide(0.45, 0.487255, width, 1), ResultState.LIKELY_AUTHENTIC)
        with mock.patch.dict(os.environ, {"IMAGE_REVIEW_BAND": "nan"}):
            with self.assertRaises(ValueError):
                review_band("IMAGE", 0.23)

    def test_states(self):
        self.assertEqual(decide(0.9, 0.5, 0.1, 1.0), ResultState.LIKELY_MANIPULATED)
        self.assertEqual(decide(0.1, 0.5, 0.1, 1.0), ResultState.LIKELY_AUTHENTIC)
        self.assertEqual(decide(0.55, 0.5, 0.1, 1.0), ResultState.INCONCLUSIVE)
        self.assertEqual(decide(0.99, 0.5, 0.1, 0.3, 0.5), ResultState.INSUFFICIENT_FACES)

    def test_no_checkpoint_gives_model_unavailable(self):
        out = analyse_video("/nonexistent.mp4", None)
        self.assertEqual(out.state, ResultState.MODEL_UNAVAILABLE)
        self.assertIsNone(out.probability_fake)


class DatasetTests(SimpleTestCase):
    def _ffpp_rows(self):
        rows = [D.VideoRecord(f"o/{i}.mp4", 0, identities=i, method="original") for i in ("000", "003", "100", "200")]
        rows += [D.VideoRecord("f/000_003.mp4", 1, identities="000|003", method="Deepfakes"),
                 D.VideoRecord("f/100_200.mp4", 1, identities="100|200", method="FaceSwap"),
                 D.VideoRecord("f/003_100.mp4", 1, identities="003|100", method="Face2Face")]
        return rows

    def test_union_find_groups_source_and_target(self):
        rows = D.assign_groups(self._ffpp_rows())
        groups = {r.video_path: r.group for r in rows}
        # 000-003-100-200 are all connected through swaps -> one group
        self.assertEqual(len(set(groups.values())), 1)

    def test_group_split_has_no_leakage(self):
        rows = []
        for g in range(60):
            rows.append(D.VideoRecord(f"r{g}.mp4", 0, identities=f"id{g}"))
            rows.append(D.VideoRecord(f"f{g}.mp4", 1, identities=f"id{g}|id{(g + 1) % 60 if g % 3 == 0 else g}"))
        D.assign_groups(rows)
        D.group_split(rows, 0.15, 0.15, seed=3)
        self.assertEqual(D.check_leakage(rows), [])
        self.assertTrue({"train", "val", "test"} <= {r.split for r in rows})

    def test_leakage_detector_catches_violation(self):
        rows = [D.VideoRecord("a.mp4", 0, group="g", identities="x", split="train"),
                D.VideoRecord("b.mp4", 1, group="g", identities="x", split="test")]
        self.assertTrue(D.check_leakage(rows))

    def test_duplicate_hash_is_grouped(self):
        rows = [D.VideoRecord("a.mp4", 0, identities="p1", sha256="abc"),
                D.VideoRecord("b.mp4", 0, identities="p2", sha256="abc")]
        D.assign_groups(rows)
        self.assertEqual(rows[0].group, rows[1].group)

    def test_official_ffpp_split_assignment(self):
        rows = self._ffpp_rows()
        id_split = {"000": "train", "003": "train", "100": "test", "200": "test"}
        kept = D.ffpp_official_split(rows, id_split)
        self.assertNotIn("f/003_100.mp4", [r.video_path for r in kept])      # cross-split pair dropped
        self.assertEqual(D.check_leakage(kept), [])

    def test_balance_is_method_stratified(self):
        rows = [D.VideoRecord(f"r{i}", 0) for i in range(4)]
        rows += [D.VideoRecord(f"{m}{i}", 1, method=m) for m in D.FFPP_METHODS for i in range(4)]
        out = D.balance(rows, 1.0)
        fakes = [r for r in out if r.label == 1]
        self.assertEqual(len(fakes), 4)
        self.assertEqual(len({r.method for r in fakes}), 4)

    def test_manifest_roundtrip_and_validation(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "real").mkdir()
            (Path(d) / "fake").mkdir()
            make_video(Path(d) / "real" / "p1_a.mp4")
            make_video(Path(d) / "fake" / "p1_b.mp4", seed=1)
            rows = [D.probe(r) for r in D.rows_folders(d)]
            self.assertTrue(all(r.readable == 1 and len(r.sha256) == 64 for r in rows))
            D.assign_groups(rows)
            self.assertEqual(len({r.group for r in rows}), 1)          # p1 real + p1 fake share a group
            p = D.write_manifest(rows, Path(d) / "m.csv")
            back = D.read_manifest(p)
            self.assertEqual([r.sha256 for r in back], [r.sha256 for r in rows])
            self.assertEqual(back[0].frames, rows[0].frames)
            bad = Path(d) / "real" / "broken.mp4"
            bad.write_bytes(b"\x00" * 100)
            self.assertEqual(D.probe(D.VideoRecord(str(bad), 0)).readable, 0)


class PreprocessTests(SimpleTestCase):
    def test_config_digest_changes_with_settings(self):
        self.assertNotEqual(PreprocessConfig(num_frames=16).digest(), PreprocessConfig(num_frames=8).digest())
        self.assertEqual(PreprocessConfig().digest(), PreprocessConfig().digest())

    @skipUnless(detector_available(), "no face detector (YuNet missing, OpenCV without Haar)")
    def test_blank_video_has_no_usable_faces_and_records_detector(self):
        with tempfile.TemporaryDirectory() as d:
            v = make_video(Path(d) / "blank.mp4", frames=20, blank=True)
            cfg = PreprocessConfig(num_frames=8)
            tr = extract_face_track(v, FaceCropper(config=cfg), cfg)
            self.assertEqual(tr.faces.shape, (8, 224, 224, 3))
            self.assertEqual(tr.face_ratio, 0.0)
            self.assertIn(tr.detector, ("yunet", "haar"))
            self.assertEqual(tr.config_digest, cfg.digest())

    @skipUnless(detector_available(), "no face detector (YuNet missing, OpenCV without Haar)")
    def test_short_video_is_padded_with_unusable_frames(self):
        with tempfile.TemporaryDirectory() as d:
            v = make_video(Path(d) / "short.mp4", frames=3, blank=True)
            cfg = PreprocessConfig(num_frames=8)
            tr = extract_face_track(v, FaceCropper(config=cfg), cfg)
            self.assertEqual(len(tr.mask), 8)
            self.assertFalse(tr.mask[3:].any())

    def test_freq_features_shape_and_normalisation(self):
        faces = np.random.default_rng(0).integers(0, 255, (4, 224, 224, 3), dtype=np.uint8)
        f = freq_features(faces)
        self.assertEqual(f.shape, (4, 64))
        np.testing.assert_allclose(f.mean(1), 0, atol=1e-4)
        self.assertEqual(freq_features(faces, extras=True).shape, (4, 68))
        # brightness invariance of the profile (per-frame mean removal + z-norm)
        g = freq_features(np.clip(faces.astype(int) + 10, 0, 255).astype(np.uint8))
        self.assertLess(np.abs(f - g).mean(), 0.1)

    def test_jpeg_roundtrip_shape(self):
        faces = np.random.default_rng(0).integers(0, 255, (3, 224, 224, 3), dtype=np.uint8)
        self.assertEqual(jpeg_roundtrip(faces).shape, faces.shape)


class NetTests(SimpleTestCase):
    def test_all_heads_forward_with_mask(self):
        rgb, frq = torch.randn(2, 8, 32), torch.randn(2, 8, 64)
        mask = torch.ones(2, 8, dtype=torch.bool)
        mask[1, :] = False                                   # a video with no usable face must not NaN
        for h in ("frame_prob", "frame_logit", "mean", "max", "lstm", "gru", "tcn", "attn", "fusion"):
            m = build_any_head(h, 32, freq_dim=64, hid=16).eval()
            z, _ = m(rgb, frq, mask)
            self.assertEqual(z.shape, (2,), h)
            self.assertTrue(torch.isfinite(z).all(), h)

    def test_fusion_modes_and_gates(self):
        rgb, frq = torch.randn(3, 8, 32), torch.randn(3, 8, 64)
        for fusion in FusionHead.FUSIONS:
            m = FusionHead(32, 64, hid=16, fusion=fusion).eval()
            z, ex = m(rgb, frq)
            self.assertEqual(ex["gates"].shape, (3, 3))
            torch.testing.assert_close(ex["gates"].sum(1), torch.ones(3))
            if fusion == "equal":
                torch.testing.assert_close(ex["gates"], torch.full((3, 3), 1 / 3))

    def test_stream_ablation_zeroes_inactive_gates(self):
        m = FusionHead(32, 64, hid=16, streams="af").eval()
        _, ex = m(torch.randn(2, 8, 32), torch.randn(2, 8, 64))
        self.assertTrue((ex["gates"][:, 1] < 1e-4).all())
        self.assertEqual(ex["aux"].shape, (2, 2))

    def test_modality_dropout_never_hides_all_streams(self):
        m = FusionHead(32, 64, hid=16, mod_drop=1.0).train()
        for _ in range(20):
            hidden = m._drop_mask(64, torch.device("cpu"))
            self.assertFalse(hidden.all(1).any())

    def test_motion_features(self):
        rgb = torch.arange(4.0).view(1, 4, 1).repeat(1, 1, 3)
        d = motion_features(rgb)
        self.assertEqual(d[0, 0].abs().sum(), 0)
        self.assertTrue(torch.all(d[0, 1:] == 1))
        mask = torch.tensor([[True, False, True, True]])
        dm = motion_features(rgb, mask=mask)
        self.assertTrue(torch.all(dm[0, 1:3] == 0))          # diffs touching a missing face are zeroed
        self.assertEqual(motion_features(rgb, "both").shape[-1], 6)


class TrainingSmokeTests(SimpleTestCase):
    """Genuine optimisation on a SYNTHETIC fixture: proves the loop learns, calibrates and saves."""

    def test_train_head_end_to_end_and_checkpoint_load(self):
        from ml.train_head import main
        with tempfile.TemporaryDirectory() as d:
            feats = make_feature_cache(Path(d) / "feats", n_train=64, n_val=32, n_test=32, T=6, D=None, signal=1.0)
            m = main(["--feats", str(feats), "--head", "fusion", "--epochs", "5", "--hid", "32", "--seeds", "2",
                      "--out", f"{d}/ck", "--results", f"{d}/res", "--device", "cpu"])
            self.assertGreater(m["per_seed"][42]["val_auc"], 0.8)
            self.assertEqual(m["calibration"]["method"], "platt")
            self.assertTrue(Path(f"{d}/res/results.csv").exists())
            # selection is on validation AUC, never on test
            best_val = max(v["val_auc"] for v in m["per_seed"].values())
            self.assertEqual(m["per_seed"][m["selected_seed"]]["val_auc"], best_val)
            load_checkpoint.cache_clear()
            self.enterContext(mock.patch.dict(os.environ, {"VERITAS_ALLOW_SYNTHETIC_CHECKPOINT": "1"}))
            model, ck, _ = load_checkpoint(m["checkpoint"], torch.device("cpu"))
            self.assertEqual(ck["format"], "veritas-v3")
            self.assertIn("calibration", ck)

    def test_checkpoint_without_metrics_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.pt"
            torch.save({"format": "veritas-v3", "kind": "head", "backbone": "mobilenet_v3_small"}, p)
            load_checkpoint.cache_clear()
            from ml.inference import InferenceError
            with self.assertRaises(InferenceError):
                load_checkpoint(str(p))

    def test_analyse_video_with_mocked_face_track(self):
        """Full decision path with a trained-on-fixture head; the face track is mocked because
        synthetic videos contain no real faces. Output must be a valid state with calibrated p."""
        from ml.train_head import main
        with tempfile.TemporaryDirectory() as d:
            feats = make_feature_cache(Path(d) / "feats", n_train=32, n_val=16, n_test=16, T=4, D=None)
            m = main(["--feats", str(feats), "--head", "fusion", "--epochs", "2", "--hid", "16",
                      "--out", f"{d}/ck", "--results", f"{d}/res", "--device", "cpu"])
            vid = make_video(Path(d) / "v.mp4", frames=12)
            faces = np.random.default_rng(0).integers(0, 255, (4, 224, 224, 3), dtype=np.uint8)
            track = FaceTrack(faces, np.array([True, True, True, False]), [0, 3, 7, 11], "yunet",
                              sharpness=[10.0] * 3, face_px=[80.0] * 3, config_digest="x")
            load_checkpoint.cache_clear()
            from ml.inference import InferenceError
            with self.assertRaises(InferenceError):          # fixture-trained heads are refused by default
                load_checkpoint(m["checkpoint"])
            load_checkpoint.cache_clear()
            self.enterContext(mock.patch.dict(os.environ, {"VERITAS_ALLOW_SYNTHETIC_CHECKPOINT": "1"}))
            self.enterContext(mock.patch("ml.inference._cropper", return_value=None))   # track is mocked
            with mock.patch("ml.inference.extract_face_track", return_value=track):
                out = analyse_video(str(vid), m["checkpoint"])
            self.assertIn(out.state, (ResultState.LIKELY_AUTHENTIC, ResultState.LIKELY_MANIPULATED, ResultState.INCONCLUSIVE))
            self.assertTrue(out.calibrated)
            self.assertTrue(0 <= out.probability_fake <= 1)
            self.assertEqual(set(out.streams["gates"]), {"appearance", "motion", "frequency"})
            self.assertEqual(len(out.timeline), 4)
            self.assertEqual(out.detector, "yunet")
            for k in ("face_extraction_ms", "model_ms", "total_ms"):
                self.assertIn(k, out.timings_ms)
            json.dumps(out.to_dict())                          # serialisable for the web layer

            low = FaceTrack(faces, np.array([True, False, False, False]), [0, 3, 7, 11], "yunet")
            with mock.patch("ml.inference.extract_face_track", return_value=low):
                self.assertEqual(analyse_video(str(vid), m["checkpoint"]).state, ResultState.INSUFFICIENT_FACES)

    def test_missing_detector_reports_model_unavailable(self):
        from ml.faces import DetectorUnavailable
        from ml.train_head import main
        with tempfile.TemporaryDirectory() as d:
            feats = make_feature_cache(Path(d) / "feats", n_train=16, n_val=8, n_test=8, T=4, D=None)
            m = main(["--feats", str(feats), "--head", "gru", "--epochs", "1", "--hid", "16",
                      "--out", f"{d}/ck", "--results", f"{d}/res", "--device", "cpu"])
            vid = make_video(Path(d) / "v.mp4", frames=12)
            load_checkpoint.cache_clear()
            self.enterContext(mock.patch.dict(os.environ, {"VERITAS_ALLOW_SYNTHETIC_CHECKPOINT": "1"}))
            with mock.patch("ml.inference._cropper", side_effect=DetectorUnavailable("x")):
                out = analyse_video(str(vid), m["checkpoint"])
            self.assertEqual(out.state, ResultState.MODEL_UNAVAILABLE)
            self.assertIsNone(out.probability_fake)

    def test_unreadable_video_is_unsupported(self):
        from ml.train_head import main
        with tempfile.TemporaryDirectory() as d:
            feats = make_feature_cache(Path(d) / "feats", n_train=16, n_val=8, n_test=8, T=4, D=None)
            m = main(["--feats", str(feats), "--head", "gru", "--epochs", "1", "--hid", "16",
                      "--out", f"{d}/ck", "--results", f"{d}/res", "--device", "cpu"])
            bad = Path(d) / "bad.mp4"
            bad.write_bytes(b"not a video")
            load_checkpoint.cache_clear()
            self.enterContext(mock.patch.dict(os.environ, {"VERITAS_ALLOW_SYNTHETIC_CHECKPOINT": "1"}))
            self.assertEqual(analyse_video(str(bad), m["checkpoint"]).state, ResultState.UNSUPPORTED_VIDEO)


class OnnxParityTests(SimpleTestCase):
    def test_onnx_export_matches_pytorch(self):
        import onnxruntime as ort
        from ml.benchmark import export_onnx
        from ml.nets import Backbone, VideoModel, build_head
        bb = Backbone("mobilenet_v3_small", pretrained=False)
        m = VideoModel(bb, build_head("fusion", bb.dim, freq_dim=64, hid=32)).eval()
        v, f = torch.rand(1, 4, 3, 112, 112), torch.randn(1, 4, 64)
        with torch.no_grad():
            ref = m(v, f).numpy()
        with tempfile.TemporaryDirectory() as d:
            export_onnx(m, (v, f), f"{d}/m.onnx", ["frames", "freq"])
            out = ort.InferenceSession(f"{d}/m.onnx", providers=["CPUExecutionProvider"]).run(
                None, {"frames": v.numpy(), "freq": f.numpy()})[0]
        np.testing.assert_allclose(out, ref, atol=1e-4)


class ReportTests(SimpleTestCase):
    def test_report_excludes_synthetic_and_never_invents_metrics(self):
        from ml.report import build, mean_of
        with tempfile.TemporaryDirectory() as d:
            res = Path(d) / "res"
            res.mkdir()
            # hand-written rows exercise the parser only (no accuracy is claimed anywhere)
            (res / "results.csv").write_text(
                "run_id,approach,backbone,head,synthetic,test_roc_auc,gmacs\n"
                "a,C,efficientnet_b0,fusion,True,0.99,6.16\n"
                "b,B,efficientnet_b0,gru,False,0.81±0.01,6.16\n")
            prov = build(res, Path(d) / "nobench", Path(d) / "out")
            self.assertEqual(prov["real_runs"], 1)
            table = (Path(d) / "out" / "accuracy.md").read_text()
            self.assertIn("0.81±0.01", table)
            self.assertNotIn("0.99", table)
            self.assertIn("--", table)                     # missing metrics stay missing
            self.assertFalse((Path(d) / "out" / "efficiency.md").exists())
        self.assertEqual(mean_of("0.8123±0.0100"), 0.8123)
        self.assertIsNone(mean_of(""))

    def test_faces_dir_requires_unambiguous_cache(self):
        from ml.prepare import faces_dir
        with tempfile.TemporaryDirectory() as d:
            for dig in ("aaa", "bbb"):
                (Path(d) / dig).mkdir()
                (Path(d) / dig / "preprocess.json").write_text("{}")
            with self.assertRaises(FileNotFoundError):
                faces_dir(d)
            self.assertEqual(faces_dir(d, "bbb").name, "bbb")


class FolderLayoutTests(SimpleTestCase):
    def test_multi_identity_fakes_join_both_groups(self):
        from ml.datasets import assign_groups, rows_folders
        with tempfile.TemporaryDirectory() as d:
            for rel in ("real/p01_a.mp4", "real/p02_a.mp4", "real/p03_a.mp4", "fake/p01+p02_0.mp4"):
                (Path(d) / rel).parent.mkdir(parents=True, exist_ok=True)
                (Path(d) / rel).write_bytes(b"x")
            rows = assign_groups(rows_folders(d, "synthD"))
            g = {Path(r.video_path).stem: r.group for r in rows}
            self.assertEqual(g["p01_a"], g["p02_a"])
            self.assertEqual(g["p01_a"], g["p01+p02_0"])
            self.assertNotEqual(g["p03_a"], g["p01_a"])


class WildDeepfakeAdapterTests(SimpleTestCase):
    """The WildDeepfake adapter on a tiny synthetic archive with the dataset's layout."""

    def _tar(self, root, vid, cls, seqs):
        import io
        import tarfile
        import cv2
        p = Path(root) / f"{vid}.tar"
        with tarfile.open(p, "w") as tf:
            for seq, n in seqs.items():
                for k in range(n):
                    img = np.full((224, 224, 3), (k * 7) % 255, np.uint8)
                    data = cv2.imencode(".png", img)[1].tobytes()
                    ti = tarfile.TarInfo(f"./{vid}/{cls}/{seq}/{100 + 5 * k}.png")
                    ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))
        return p

    def test_listing_parsed_and_sampling_uniform(self):
        from ml import wilddeepfake as W
        listing = {"siblings": [
            {"rfilename": "deepfake_in_the_wild/fake_train/7.tar.gz", "size": 10, "lfs": {"sha256": "ab", "size": 10}},
            {"rfilename": "deepfake_in_the_wild/real_test/3.tar.gz", "size": 5},
            {"rfilename": "README.md", "size": 1}]}
        files = W.parse_listing(listing)
        self.assertEqual([(f["folder"], f["label"], f["official_split"]) for f in files],
                         [("fake_train", 1, "train"), ("real_test", 0, "test")])
        self.assertEqual(W.sample_indices(100, 16)[0], 0)
        self.assertEqual(W.sample_indices(100, 16)[-1], 99)
        self.assertEqual(W.sample_indices(5, 16), [0, 1, 2, 3, 4])

    def test_process_tar_writes_strips_and_pads_short_sequences(self):
        from ml import wilddeepfake as W
        from ml.faces import load_strip
        cfg = W.cache_config()
        with tempfile.TemporaryDirectory() as d:
            tar = self._tar(d, "12", "fake", {"0": 40, "1": 6})
            entry = {"path": "deepfake_in_the_wild/fake_train/12.tar.gz", "folder": "fake_train", "archive_id": "12",
                     "label": 1, "official_split": "train"}
            rows = W.process_tar(tar, entry, Path(d), cfg)
            self.assertEqual(len(rows), 2)
            by_len = {r["frames"]: r for r in rows}
            self.assertEqual(by_len[40]["mask"], "1" * 16)
            self.assertEqual(by_len[6]["mask"], "1" * 6 + "0" * 10)
            self.assertTrue(all(r["group"] == "wdf-train-12" for r in rows))
            self.assertEqual(load_strip(Path(d) / f"{rows[0]['uid']}.jpg").shape, (16, 224, 224, 3))
            wrong = dict(entry, label=0, folder="real_train")
            with self.assertRaises(ValueError):                 # class folder must agree with the archive's split
                W.process_tar(tar, wrong, Path(d), cfg)

    def test_val_is_grouped_and_carved_from_official_train(self):
        from ml import wilddeepfake as W
        rows = []
        for split, n in (("train", 40), ("test", 10)):
            for a in range(n):
                for s in range(3):                              # 3 sequences per source video
                    rows.append({"video_path": f"{split}/{a}/{s}", "label": a % 2, "group": f"wdf-{split}-{a}",
                                 "method": "", "official_split": split, "frames": 50})
        recs = W.make_splits(rows, 0.15, 42)
        self.assertEqual({r.split for r in recs if r.group.startswith("wdf-test")}, {"test"})
        self.assertIn("val", {r.split for r in recs})
        self.assertEqual(D.check_leakage(recs), [])


class CrossValidationSelectionTests(SimpleTestCase):
    """EXP-WDF-CV machinery on SYNTHETIC features (code paths only)."""

    def test_grouped_folds_partition_without_leakage(self):
        from ml.cv_select import grouped_folds
        groups = np.array([f"v{i // 3}" for i in range(90)])          # 30 videos x 3 sequences
        folds = grouped_folds(groups, 5, seed=1)
        allidx = np.concatenate(folds)
        self.assertEqual(sorted(allidx.tolist()), list(range(90)))
        for i in range(5):
            for j in range(i + 1, 5):
                self.assertFalse(set(groups[folds[i]]) & set(groups[folds[j]]))
        self.assertEqual({len(f) for f in folds}, {18})

    def test_choose_breaks_ties_towards_cheapest(self):
        from ml.cv_select import choose
        rs = [{"params": {"--epochs": 20, "--hid": 128, "--wd": 0.01}, "mean_auc": 0.80},
              {"params": {"--epochs": 10, "--hid": 64, "--wd": 0.1}, "mean_auc": 0.797},
              {"params": {"--epochs": 5, "--hid": 64, "--wd": 0.1}, "mean_auc": 0.70}]
        self.assertEqual(choose(rs, 0.005)["params"]["--epochs"], 10)

    def test_cv_never_reads_val_or_test_and_final_uses_fixed_epochs(self):
        from ml import cv_select
        with tempfile.TemporaryDirectory() as d:
            feats = make_feature_cache(Path(d) / "feats", n_train=60, n_val=30, n_test=30, T=4, D=None)
            cfg = {"name": "t", "description": "test", "k": 3, "fold_seed": 0, "cv_seed": 0, "tie": 0.0,
                   "final_seeds": 1, "approaches": {"A": {"feats": str(feats), "base": {"--head": "frame_prob"},
                                                          "grid": {"--epochs": [1, 2]}}}}
            cp = Path(d) / "cfg.json"
            cp.write_text(json.dumps(cfg))
            real_load = cv_select.load_split
            seen = []
            with mock.patch.object(cv_select, "load_split", side_effect=lambda p: seen.append(Path(p).name) or real_load(p)):
                st = cv_select.main([str(cp), "--skip-final", "--results", str(Path(d) / "res")])
            self.assertEqual(set(seen), {"train.npz"})
            self.assertEqual(len(st["approaches"]["A"]["results"]), 2)
            self.assertIn(st["approaches"]["A"]["chosen"]["params"]["--epochs"], (1, 2))
            st = cv_select.main([str(cp), "--results", str(Path(d) / "res"), "--checkpoints", str(Path(d) / "ck")])   # resumes CV, runs the final model
            self.assertTrue(Path(st["approaches"]["A"]["final_run"]).exists())


class GroundedExplanationTests(SimpleTestCase):
    """RD-21: the explanation layer only restates model outputs and never decides."""

    def _report(self, state, p):
        return {"state": state, "probability_fake": p, "threshold": 0.42, "band": 0.1, "calibrated": True,
                "face": {"face_ratio": 0.875, "multi_face_frames": 0},
                "streams": {"gates": {"appearance": 0.7, "motion": 0.2, "frequency": 0.1}},
                "evaluation": {"test_roc_auc": 0.808, "dataset": "wilddeepfake"}}

    def test_state_is_copied_never_changed(self):
        from ml.explain import grounded_explanation, verify
        for state, p in (("likely_manipulated", 0.9), ("likely_authentic", 0.1), ("inconclusive", 0.45)):
            e = grounded_explanation(self._report(state, p))
            self.assertEqual(e["state"], state)
            self.assertFalse(e["decides"])
            text = " ".join(e["sentences"])
            self.assertTrue(verify(text, e["facts"]), text)       # every % is a fact, no foreign state claim
            self.assertIn("not proof", text)
            if state == "inconclusive":
                self.assertNotIn("likely manipulated", text.lower())

    def test_verify_rejects_invented_numbers_and_states(self):
        from ml.explain import grounded_explanation, verify
        e = grounded_explanation(self._report("inconclusive", 0.45))
        self.assertFalse(verify("The probability is 97.0%.", e["facts"]))
        self.assertFalse(verify("The video is likely manipulated.", e["facts"]))
        self.assertFalse(verify("This proves the face was swapped.", e["facts"]))
        self.assertTrue(verify("The score is 45.0%, close to the 42.0% threshold.", e["facts"]))

    def test_no_score_states(self):
        from ml.explain import grounded_explanation
        e = grounded_explanation({"state": "insufficient_faces", "face": {"face_ratio": 0.25}})
        self.assertIn("25%", " ".join(e["sentences"]))
        self.assertNotIn("probability_fake", e["facts"])
        e = grounded_explanation({"state": "model_unavailable"})
        self.assertEqual(len(e["sentences"]), 1)
