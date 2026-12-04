"""Integration checks: output routing, metadata preservation and final-test gates."""

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    from . import pipeline
except ImportError:
    import pipeline


class PipelineChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def settings(self):
        return dict(schema_version=1, classes=pipeline.CLASSES, temperature=2.0,
                    review_threshold=0.8,
                    model=dict(variant="layer4", seed=0, hidden=256,
                               dropout=0.3, unfreeze_layer4=True))

    def test_output_keeps_identifiers_and_routes_uncertain_patch(self):
        rows = [dict(path="India/a.jpg", photo_id="India_a", label="D00"),
                dict(path="Japan/b.jpg", photo_id="Japan_b", label="D20")]
        out = self.root / "triage.csv"
        pipeline.write_output(out, rows, np.array([[12., 0., 0., 0.], [0., 0., 0., 0.]]),
                              self.settings(), {"mode": "logits"})
        with out.open(newline="", encoding="utf-8") as stream:
            actual = list(csv.DictReader(stream))
        self.assertEqual([r["path"] for r in actual], [r["path"] for r in rows])
        self.assertEqual(actual[0]["triage_action"], "record_prediction")
        self.assertEqual(actual[1]["triage_action"], "human_review")
        self.assertEqual(actual[1]["label"], "D20")
        self.assertAlmostEqual(sum(float(actual[1]["prob_" + c]) for c in pipeline.CLASSES), 1.0)
        with self.assertRaises(FileExistsError):
            pipeline.write_output(out, rows, np.zeros((2, 4)), self.settings(), {})

    def test_photo_leakage_is_rejected_before_inference(self):
        source = self.root / "splits.csv"
        source.write_text("path,label,country,photo_id,split\n"
                          "India/a.jpg,D00,India,India_same,dev\n"
                          "India/b.jpg,D10,India,India_same,test\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "crosses partitions"):
            pipeline.read_partition(source, "dev")

    def test_final_test_requires_explicit_permission_before_loading_torch(self):
        source = self.root / "splits.csv"
        source.write_text("path,label,country,photo_id,split\n"
                          "India/a.jpg,D00,India,India_a,test\n", encoding="utf-8")
        settings = self.settings()
        settings["provenance"] = {"split_sha256": pipeline.sha256(source)}
        config = self.root / "settings.json"
        config.write_text(json.dumps(settings), encoding="utf-8")
        checkpoint = self.root / "unloaded.pt"
        checkpoint.write_bytes(b"not a checkpoint; the test gate must run first")
        argv = ["pipeline.py", "images", "--checkpoint", str(checkpoint),
                "--data-root", str(self.root), "--settings", str(config),
                "--splits", str(source), "--split", "test", "--out", str(self.root / "test.csv")]
        with patch("sys.argv", argv), patch.object(pipeline, "image_logits") as inference:
            with self.assertRaises(SystemExit) as stopped:
                pipeline.main()
            self.assertEqual(stopped.exception.code, 2)
            inference.assert_not_called()
        self.assertFalse((self.root / "test.csv").exists())

    def test_existing_output_and_all_review_sentinel(self):
        settings = self.settings()
        settings["review_threshold"] = float(np.nextafter(1.0, np.inf))
        config = self.root / "settings.json"
        config.write_text(json.dumps(settings), encoding="utf-8")
        self.assertGreater(pipeline.read_settings(config)["review_threshold"], 1)
        out = self.root / "all_review.csv"
        result = pipeline.write_output(out, [{"path": "x.jpg"}], np.array([[100., 0., 0., 0.]]),
                                       settings, {})
        self.assertEqual(result["review_count"], 1)

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow is optional for image-mode checks")
    def test_raw_crop_matches_shifted_square_resize_and_jpeg(self):
        from PIL import Image

        # A tall damage box near the upper-right image edge: the 50.6-pixel
        # square must shift left and down rather than use black padding.
        pixels = np.random.default_rng(18).integers(0, 256, (80, 128, 3), dtype=np.uint8)
        image = Image.fromarray(pixels)
        box = dict(xmin="110", ymin="2", xmax="126", ymax="48")
        actual = pipeline.crop_like_p1(image, box)
        expected_file = self.root / "p1_patch.jpg"
        # P1's int truncation gives (77, 0, 128, 50), then LANCZOS and JPEG95.
        image.crop((77, 0, 128, 50)).resize((224, 224), Image.Resampling.LANCZOS).save(
            expected_file, quality=95
        )
        with Image.open(expected_file) as expected:
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected.convert("RGB")))
        self.assertEqual(actual.size, (224, 224))

    def test_raw_box_lookup_retains_indices_of_skipped_tiny_boxes(self):
        source = self.root / "boxes.csv"
        source.write_text("country,photo_id,label,xmin,ymin,xmax,ymax\n"
                          "India,India_a.jpg,D44,1,1,50,50\n"
                          "India,India_a.jpg,D00,1,1,1.5,3\n"
                          "India,India_a.jpg,D40,4,5,20,30\n", encoding="utf-8")
        lookup = pipeline.raw_box_lookup(source)
        self.assertEqual(set(lookup), {"India/India_a_0.jpg", "India/India_a_1.jpg"})
        self.assertEqual(lookup["India/India_a_1.jpg"]["label"], "D40")


if __name__ == "__main__":
    unittest.main()
