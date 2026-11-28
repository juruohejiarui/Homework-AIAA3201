"""Calibration grouping and objective checks, independent of test labels."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from explore_b.static.nyu_mat import fit, pinned, scene_split


class CalibrationProtocolTest(unittest.TestCase):
    def test_scene_groups_are_disjoint_and_reproducible(self):
        scenes = {1: 'room_a', 2: 'room_a', 3: 'room_b', 4: 'room_c'}
        a, b = scene_split(list(scenes), scenes, 2026, .3)
        self.assertEqual((a, b), scene_split(list(scenes), scenes, 2026, .3))
        self.assertFalse({scenes[i] for i in a} & {scenes[i] for i in b})
        self.assertEqual(sorted(a+b), list(scenes))

    def test_all_methods_recover_one_shared_scale(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = {'depths': np.stack([np.full((640, 480), 2.), np.full((640, 480), 4.)])}
            for i in (1, 2):
                np.save(root/f'{i:04d}.npy', np.full((480, 640), 4.*i))
            for scale in fit([1, 2], root, source).values():
                self.assertAlmostEqual(scale, .5)

    def test_prediction_validation_and_frozen_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            np.save(root/'0001.npy', np.zeros((480, 640)))
            with self.assertRaises(ValueError):
                fit([1], root, {'depths': np.ones((1, 640, 480))})
            pinned(root/'frozen.json', {'scale': .5})
            pinned(root/'frozen.json', {'scale': .5})
            with self.assertRaises(ValueError):
                pinned(root/'frozen.json', {'scale': .6})
