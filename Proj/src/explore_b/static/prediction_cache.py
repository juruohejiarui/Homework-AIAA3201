"""Validation for native NYU metric prediction caches."""

import numpy as np


def valid_map(path):
    prediction = np.load(path)
    if (prediction.dtype != np.float32 or prediction.shape != (480, 640)
            or not np.isfinite(prediction).all() or (prediction <= 0).any()):
        raise ValueError(f'Invalid raw metric cache: {path}')
