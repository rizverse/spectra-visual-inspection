import base64
import unittest

import cv2 as cv
import numpy as np

from spectra.data import verify_disjoint
from spectra.demo import paired_response
from spectra.metrics import mask_counts, mask_summary, rank_metrics
from spectra.paired import inspect
from spectra.scoring import Bank, classical, image_score
from spectra.stress import transform
from v1.benchmark import scene


class MetricsTests(unittest.TestCase):
    def test_mask_counts_ignore_invalid_pixels(self):
        pred = np.array([True, True, False, True, False])
        truth = np.array([True, False, True, False, True])
        valid = np.array([True, True, True, False, False])
        counts = mask_counts(pred, truth, valid)
        self.assertEqual(counts, {"tp": 1, "fp": 1, "fn": 1})
        self.assertAlmostEqual(mask_summary([counts])["iou"], 1 / 3)
        self.assertEqual(mask_summary([counts])["f1"], 0.5)
        self.assertIsNone(mask_summary([])["f1"])

    def test_ranking_and_ties(self):
        self.assertEqual(rank_metrics([.1, .9], [False, True]), {"ap": 1, "auroc": 1})
        self.assertEqual(rank_metrics([.5, .5], [False, True]), {"ap": .5, "auroc": .5})
        self.assertIsNone(rank_metrics([], [])["ap"])
        self.assertIsNone(rank_metrics([.9], [True])["auroc"])


class DataTests(unittest.TestCase):
    def test_leakage_by_group_or_image(self):
        fit = dict(group="one", sha256="same", partition="fit")
        with self.assertRaisesRegex(ValueError, "group"):
            verify_disjoint([fit, dict(group="one", sha256="other", partition="test")])
        with self.assertRaisesRegex(ValueError, "sha256"):
            verify_disjoint([fit, dict(group="two", sha256="same", partition="dev")])
        verify_disjoint([fit, dict(group="two", sha256="other", partition="test")])


class PipelineTests(unittest.TestCase):
    def test_empty_and_constant_are_rejected(self):
        blank = np.zeros((320, 480), np.uint8)
        with self.assertRaisesRegex(ValueError, "nonempty"):
            inspect(blank, blank[:0])
        with self.assertRaisesRegex(ValueError, "texture"):
            inspect(blank, blank)
        with self.assertRaisesRegex(ValueError, "fitting"):
            Bank.fit([])

    def test_identity_and_known_defect(self):
        ref, _, truth, _ = scene(301)
        photo, common, affine = transform(ref, truth, 301, 0, 1, 0)
        np.testing.assert_array_equal(affine, [[1, 0, 0], [0, 1, 0]])
        self.assertTrue(common.all())
        result = inspect(ref, photo, evaluation_support=common)
        counts = mask_counts(result.masks["full"], truth, result.valid)
        self.assertGreater(mask_summary([counts])["f1"], .8)

    def test_scoring_and_constant_features(self):
        normal = np.full((192, 192, 3), 127, np.uint8)
        bank = Bank.fit([classical(normal)])
        self.assertEqual(image_score(bank.score(classical(normal))), 0)
        changed = normal.copy()
        changed[70:105, 70:105] = 20
        scores = bank.score(classical(changed))
        self.assertGreater(scores[80:95, 80:95].mean(), scores[:40, :40].mean())

    def test_demo_rejection_payload(self):
        ref = scene(301)[0]
        blank = np.zeros_like(ref)
        def encode(image):
            return base64.b64encode(cv.imencode(".png", image)[1]).decode()

        result = paired_response(dict(reference=encode(ref), photo=encode(blank)))
        self.assertIn("texture", result["rejection"])
        self.assertEqual(set(result["images"]), {"reference", "photo"})


if __name__ == "__main__":
    unittest.main()
