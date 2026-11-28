"""Positive global multipliers and identity-initialized image/spatial gates."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


VARIANTS = ("bi_gate", "multi_gate", "scale_regression", "unet_gate",
            "multi_gate_no_uncertainty", "multi_gate_no_penalty")


def weighted_median(values, weights):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order], dtype=np.float64)
    return float(values[order[np.searchsorted(cumulative, cumulative[-1] / 2)]])


def fit_direct(pairs):
    medians, logs, numerator, denominator, image_optima = [], [], [], [], []
    ratios, weights = [], []
    for pred, gt in pairs:
        relative = np.asarray(pred, dtype=np.float64) / gt
        ratio = 1 / relative
        weight = relative / len(relative)
        medians.append(np.median(ratio))
        logs.append(np.log(ratio).mean())
        numerator.append(relative.mean())
        denominator.append(np.square(relative).mean())
        image_optima.append(weighted_median(ratio, weight))
        ratios.append(ratio)
        weights.append(weight)
    ordered = sorted(logs)
    trim = len(ordered) // 10
    pooled_ratio, pooled_weight = np.concatenate(ratios), np.concatenate(weights)
    del ratios, weights
    direct = {
        "median": float(np.median(medians)),
        "log_bias": float(np.exp(np.mean(logs))),
        "relative_l2": float(np.sum(numerator) / np.sum(denominator)),
        "trimmed_log_bias": float(np.exp(np.mean(ordered[trim:len(ordered) - trim]))),
        "weighted_median": weighted_median(pooled_ratio, pooled_weight),
    }
    upward = [scale for scale in image_optima if scale > 1]
    up = min(1.25, float(np.median(upward))) if upward else 1.
    if not all(np.isfinite(s) and s > 0 for s in (*direct.values(), up)):
        raise ValueError("Invalid fitted scales")
    return {"direct": direct, "bank": [1., direct["median"], up],
            "up_count": len(upward), "image_count": len(logs)}


def block(in_channels, out_channels, stride=1):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
                         nn.GroupNorm(4, out_channels), nn.SiLU())


class ScaleGate(nn.Module):
    def __init__(self, variant, bank):
        super().__init__()
        self.variant = variant
        self.spatial = variant == "unet_gate"
        self.uses_uncertainty = variant != "multi_gate_no_uncertainty"
        self.register_buffer("bank", torch.tensor(bank, dtype=torch.float32))
        self.register_buffer("bounds", torch.tensor([min(bank), max(bank)]))
        channels = 5 if self.uses_uncertainty else 4
        if self.spatial:
            self.first = block(channels, 16)
            self.second = block(16, 32, 2)
            self.third = block(32, 64, 2)
            self.decode2 = block(96, 32)
            self.decode1 = block(48, 16)
            self.head = nn.Conv2d(16, 3, 1)
        else:
            self.encoder = nn.Sequential(block(channels, 16, 2), block(16, 32, 2),
                                         block(32, 64, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.head = nn.Linear(64, 1 if variant in {"bi_gate", "scale_regression"} else 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            if variant == "bi_gate":
                self.head.bias.fill_(math.log(.02 / .98))
            elif variant == "scale_regression":
                low, high = min(bank), max(bank)
                fraction = np.clip((1 - low) / (high - low), .02, .98) if high > low else .5
                self.head.bias.fill_(math.log(fraction / (1 - fraction)))
            else:
                self.head.bias[0] = math.log(98.)

    def forward(self, inputs):
        x = inputs if self.uses_uncertainty else inputs[:, :4]
        if self.spatial:
            x = F.avg_pool2d(x, 4)
            a = self.first(x)
            b = self.second(a)
            c = self.third(b)
            b_decoded = self.decode2(torch.cat((resize(c, b.shape[-2:]), b), dim=1))
            a_decoded = self.decode1(torch.cat((resize(b_decoded, a.shape[-2:]), a), dim=1))
            logits = self.head(a_decoded)
            weights = logits.softmax(dim=1)
            scale = (weights * self.bank[None, :, None, None]).sum(dim=1, keepdim=True)
        else:
            logits = self.head(self.encoder(x))
            if self.variant == "bi_gate":
                gate = logits.sigmoid()
                weights = torch.cat((1 - gate, gate), dim=1)
                scale = (weights * self.bank[:2]).sum(dim=1)
            elif self.variant == "scale_regression":
                weights = None
                low, high = self.bounds.unbind()
                scale = (low + (high - low) * logits.sigmoid()).squeeze(1)
            else:
                weights = logits.softmax(dim=1)
                scale = (weights * self.bank).sum(dim=1)
        return scale, weights


def resize(tensor, shape):
    return F.interpolate(tensor, size=shape, mode="bilinear", align_corners=False)


def point_scale(scale, xy):
    if scale.ndim == 1:
        return scale[:, None]
    return F.grid_sample(scale, xy[:, None], padding_mode="border",
                         align_corners=False)[:, 0, 0]


def edge_penalty(scale, inputs):
    if scale.ndim == 1:
        return scale.new_zeros(())
    depth = F.avg_pool2d(inputs[:, 3:4], 4)
    log_scale = scale.log()
    return sum((log_scale.diff(dim=axis).abs() * (-5 * depth.diff(dim=axis).abs()).exp()).mean()
               for axis in (-1, -2))
