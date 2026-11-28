"""Video calibration routers and matched guided fusion heads."""
import torch
from torch import nn
from torch.nn import functional as F

from explore_b.static.adaptive_models import block, edge_penalty, resize
from explore_b.video.blocks import SmallUNet
from explore_b.video.guided import guided_output, initialize_gates
from explore_b.video.inputs import FusionInputs
from explore_b.video.warp import pair_geometry, warp

GATES = ("image_gate", "spatial_gate")
ARCHITECTURES = ("unet_guided", "residual_guided_unet")
GEOMETRY = {"fb_relative": .01, "fb_absolute_px2": .5}
CORRECTION = .1
DEPTH_METRICS = ("abs_rel", "rmse", "d1")


def per_frame(value, mask):
    return torch.where(mask, value, 0).flatten(1).sum(1) / mask.flatten(1).sum(1).clamp_min(1)


def abs_rel(depth, gt):
    return per_frame((depth / gt.clamp_min(1e-6) - 1).abs(), gt > 0)


def depth_metrics(depth, gt, valid):
    ratio = depth / gt.clamp_min(1e-6)
    return torch.stack((
        per_frame((ratio - 1).abs(), valid),
        per_frame((depth - gt).square(), valid).sqrt(),
        per_frame((torch.maximum(ratio, ratio.clamp_min(1e-6).reciprocal()) < 1.25).float(), valid),
    ), dim=1)


class CostGate(nn.Module):
    def __init__(self, kind, bank):
        super().__init__()
        self.spatial = kind == "spatial_gate"
        self.register_buffer("bank", torch.tensor(bank, dtype=torch.float32))
        if self.spatial:
            self.network = SmallUNet(4, 3)
            head = self.network.head
        else:
            self.network = nn.Sequential(block(4, 16, 2), block(16, 32, 2), block(32, 64, 2),
                                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 3))
            head = self.network[-1]
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        with torch.no_grad():
            head.bias[1:].fill_(.05)

    def forward(self, rgb, depth):
        features = torch.cat((rgb.float() / 255, depth.clamp_min(1e-6).log()), dim=1)
        costs = self.network(F.avg_pool2d(features, 4))
        if self.spatial:
            multiplier = ((-costs / .05).softmax(1) * self.bank[None, :, None, None]).sum(1, keepdim=True)
            return resize(multiplier, depth.shape[-2:]), costs, edge_penalty(multiplier, features)
        return self.bank[costs.argmin(1), None, None, None], costs, depth.new_zeros(())

    def loss(self, batch):
        depth, gt = batch["depth"], batch["gt"]
        multiplier, costs, smooth = self(batch["rgb"], depth)
        valid = (gt > 0) & (depth > 0)
        errors = (depth / gt.clamp_min(1e-6) * self.bank[None, :, None, None] - 1).abs()
        diff = errors - errors[:, :1]
        predicted = costs - costs[:, :1]
        if not self.spatial:
            target = torch.stack([per_frame(diff[:, i:i + 1], valid) for i in range(3)], 1)
            loss = F.smooth_l1_loss(predicted, target, beta=.01, reduction="none").mean(1)
            return (loss * valid.flatten(1).any(1)).mean()
        # Match the regular 4x4 regions on the canvas (padding and invalid measurements have zero weight).
        count = F.adaptive_avg_pool2d(valid.float(), 4)
        points = count * ((gt.shape[-2] // 4) * (gt.shape[-1] // 4))
        target = F.adaptive_avg_pool2d(torch.where(valid, diff, 0), 4) / count.clamp_min(1e-6)
        error = F.smooth_l1_loss(F.adaptive_avg_pool2d(predicted, 4), target, beta=.01, reduction="none")
        regional = per_frame(error.mean(1, keepdim=True), points >= 32)
        return (abs_rel(depth * multiplier, gt) + regional).mean() + .01 * smooth


class CorrectedGuided(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        self.network = SmallUNet(12, 4, residual=architecture == "residual_guided_unet")
        initialize_gates(self.network.head)

    def forward(self, inputs):
        logits = self.network(inputs.features())
        mask = inputs.availability > 0
        count = mask.sum(dim=(-1, -2), keepdim=True)
        global_control = (torch.where(mask, logits[:, 2:3], 0).sum(dim=(-1, -2), keepdim=True)
                          / count.clamp_min(1)).tanh() * CORRECTION
        local_control = logits[:, 3:4].tanh()
        local = local_control * torch.where(local_control >= 0, CORRECTION - global_control,
                                            CORRECTION + global_control)
        output = guided_output(inputs, logits, global_control + local)
        return dict(output, global_correction=global_control, local_control=local_control)


@torch.no_grad()
def prepare(data, calibration, backward=False):
    from explore_b.video.experiment_data import reverse
    from explore_b.video.experiment_low_capacity import LowCapacityGate

    if isinstance(calibration, LowCapacityGate):
        depths = {f"{side}_depth": data[f"{side}_depth"] * calibration(
            data[f"{side}_depth"], data[mask]) for side, mask in (
                ("current", "image_valid"), ("previous", "previous_image_valid"))}
    elif isinstance(calibration, CostGate):
        # Identical deterministic gate for either occurrence of a source frame.
        depths = {f"{side}_depth": data[f"{side}_depth"] * calibration(
            data[f"{side}_rgb"], data[f"{side}_depth"])[0] for side in ("current", "previous")}
    else:
        depths = {f"{side}_depth": data[f"{side}_depth"] * calibration for side in ("current", "previous")}
    pair = {**data, **depths}
    geometry = pair_geometry(pair, GEOMETRY)
    forward = FusionInputs.from_pair(pair, geometry, geometry["rule"])
    reverse_data = reverse(pair)
    if not backward:
        return forward, reverse_data
    reverse_geo = pair_geometry(reverse_data, GEOMETRY)
    return forward, FusionInputs.from_pair(reverse_data, reverse_geo, reverse_geo["rule"])


def loss_per_frame(output, inputs, gt):
    valid = gt > 0
    relative_log = output["depth"].clamp_min(1e-6).log() - gt.clamp_min(1e-6).log()
    depth = per_frame(F.smooth_l1_loss(relative_log, torch.zeros_like(relative_log), beta=.1,
                                       reduction="none"), valid)
    available = valid & (output["visibility"] > 0)
    mixed = output["mixed_depth"].detach()
    delta = inputs.historical - inputs.current_depth
    with torch.no_grad():
        eligible = available & (delta.abs() >= .01 * inputs.current_depth.clamp_min(1e-6))
        blend = ((gt - inputs.current_depth) / torch.where(eligible, delta, 1)).clamp(0, 1)
        best = inputs.current_depth + blend * delta
        gain = ((gt - inputs.current_depth).abs() - (gt - best).abs()) / gt.clamp_min(1e-6)
        reset_valid = eligible & ((gain <= .0005) | (gain >= .0015))
        target = torch.where(available, (gt / mixed.clamp_min(1e-6) - 1).clamp(-CORRECTION, CORRECTION), 0)
        global_target = per_frame(target, available)[:, None, None, None]
        residual = target - global_target
        room = torch.where(residual >= 0, CORRECTION - global_target, CORRECTION + global_target)
        local_target = (residual / room.clamp_min(1e-6)).clamp(-1, 1)
    blend_loss = per_frame(F.binary_cross_entropy_with_logits(output["weight_logit"], blend,
                                                               reduction="none"), eligible)
    reset_loss = per_frame(F.binary_cross_entropy_with_logits(output["reset_logit"],
                                         (gain >= .001).float(), reduction="none"), reset_valid)
    global_loss = F.smooth_l1_loss(output["global_correction"] / CORRECTION,
                                  global_target / CORRECTION, beta=.1, reduction="none").flatten()
    global_loss = global_loss * available.flatten(1).any(1)
    local_loss = per_frame(F.smooth_l1_loss(output["local_control"], local_target, beta=.1,
                                            reduction="none"), available)
    penalty = per_frame(output["correction"].square(), available)
    scale_bias = per_frame(relative_log, valid).abs()
    return depth + .1 * blend_loss + .05 * reset_loss + .01 * (
        global_loss + local_loss + penalty + scale_bias)


def temporal_error(current, previous, data, inputs):
    prev_gt = data["previous_gt"]
    gt = data["current_gt"]
    warped_gt, _ = warp(prev_gt, inputs.backward)
    warped_valid, _ = warp((prev_gt > 0).float(), inputs.backward)
    warped_depth, _ = warp(previous, inputs.backward)
    mask = inputs.fb_mask & (gt > 0) & (warped_valid > .999) & (warped_depth > 0) & (current > 0)
    log = lambda value: value.clamp_min(1e-6).log()
    error = (log(current) - log(warped_depth)) - (log(gt) - log(warped_gt))
    return error, mask


def fusion_loss(model, geometry, data, step, *, return_prediction=False):
    from explore_b.video.experiment_data import reverse

    forward, backward = geometry
    current, previous = model(forward), model(backward)
    loss = (loss_per_frame(current, forward, data["current_gt"])
            + loss_per_frame(previous, backward, data["previous_gt"])) / 2
    # Supervise motion-compensated residuals in both directions from the same pair.
    temporal_forward, a = temporal_error(current["depth"], previous["depth"], data, forward)
    temporal_backward, b = temporal_error(previous["depth"], current["depth"], reverse(data), backward)
    temporal = (per_frame(temporal_forward.abs(), a) + per_frame(temporal_backward.abs(), b)) / 2
    total = loss + (.05 * min(1., step / 500)) * temporal
    return (total, current["depth"].detach()) if return_prediction else total
