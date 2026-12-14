import unittest
import numpy as np
from benchmark import scene
from panel import inspect


class InspectionTests(unittest.TestCase):
    def test_featureless(self):
        blank = np.zeros((320,480), np.uint8)
        with self.assertRaises(ValueError):
            inspect(blank,blank)

    def test_size(self):
        ref, photo, *_ = scene(0)
        with self.assertRaises(ValueError):
            inspect(ref,photo[:-1])

    def test_identical(self):
        ref = scene(4)[0]
        self.assertFalse(inspect(ref,ref)[0].any())

    def test_unrelated(self):
        with self.assertRaises(ValueError):
            inspect(scene(12)[0],scene(33)[1])

    def test_defects(self):
        for seed in [4,5,7,8]:
            with self.subTest(seed=seed):
                ref, photo, truth, _ = scene(seed)
                mask = inspect(ref,photo)[0]
                self.assertGreater((mask & truth).sum()/(mask | truth).sum(), .5)
