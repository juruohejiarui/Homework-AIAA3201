"""Shared scene boundaries and raw metric cache validation."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from explore_b.static.prediction_cache import valid_map
from depth_project.data.video_splits import validate_rows


def row(name, split, dataset='nyuv2'):
    return dict(id=name,dataset=dataset,group=name,sequence=name,split=split,
                camera='rgb',current_id='2',previous_id='1')


class MetricVideoProtocolTest(unittest.TestCase):
    def test_physical_room_cannot_cross_video_splits(self):
        rows = [row("train", "train"), row("dev", "dev"), row("test", "test", "tum")]
        validate_rows(rows, {})
        rows[1]["group"] = rows[0]["group"]
        with self.assertRaisesRegex(ValueError, "Physical group crosses splits"):
            validate_rows(rows, {})

    def test_raw_cache_requires_fp32_finite_positive_native_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'map.npy'
            np.save(p,np.ones((480,640),np.float32));valid_map(p)
            for value in (np.zeros((480,640),np.float32), np.ones((480,640),np.float64),np.ones((20,30),np.float32)):
                np.save(p,value)
                with self.assertRaises(ValueError):valid_map(p)
