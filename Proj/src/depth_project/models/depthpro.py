"""Apple's local Depth Pro reference implementation; RGB-only metric inference."""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import torch

from depth_project.models.api import ImageAdapter
from depth_project.paths import THIRD_PARTY


class DepthProAdapter(ImageAdapter):
    kind = 'metric_m'
    runtime_paths = ('third_party/ml-depth-pro/src',)

    def __init__(self, weights, fp32=True):
        sys.path.insert(0, str(THIRD_PARTY/'ml-depth-pro/src'))
        from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT, create_model_and_transforms
        config = replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=str(Path(weights)))
        self.model, self.transform = create_model_and_transforms(
            config=config, device=torch.device('cuda'),
            precision=torch.float32 if fp32 else torch.float16)
        self.model.eval().requires_grad_(False)
        self.fp32 = fp32

    @torch.inference_mode()
    def predict(self, rgb):
        # No EXIF, focal length, GT intrinsics, or test labels enter inference.
        result = self.model.infer(self.transform(rgb), f_px=None)
        return result['depth'].float().cpu().numpy().astype(np.float32, copy=False)
