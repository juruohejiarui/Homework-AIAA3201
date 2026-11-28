import torch

from explore_b.video.guided import guided_output
from explore_b.video.inputs import FusionInputs
from explore_b.video.warp import pair_geometry


def test_metric_fusion_can_reuse_history_and_rejects_invalid_history():
    current = torch.full((1, 1, 4, 5), 2.0)
    previous = torch.full_like(current, 4.0)
    previous[..., 0, 0] = 0
    rgb = torch.zeros((1, 3, 4, 5))
    flow = torch.zeros((1, 2, 4, 5))
    data = {"current_depth": current, "previous_depth": previous,
            "current_rgb": rgb, "previous_rgb": rgb, "forward": flow, "backward": flow,
            "image_valid": torch.ones_like(current, dtype=torch.bool)}
    geometry = pair_geometry(data, {"fb_relative": 0.01, "fb_absolute_px2": 0.5})
    inputs = FusionInputs.from_pair(data, geometry, torch.ones_like(current))
    guided = guided_output(inputs, torch.zeros_like(flow))
    assert guided["depth"][0, 0, 0, 0] == 2
    assert guided["historical_weight"][0, 0, 0, 0] == 0
    assert 2 < guided["depth"][0, 0, 0, 1] < 4
    assert inputs.features().shape == (1, 12, 4, 5)
