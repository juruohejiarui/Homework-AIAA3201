"""GT-dependent candidate costs and native split coordinates for router training."""
from dataclasses import dataclass

import numpy as np
import torch

from explore_b.static.adaptive_data import cache_file, crop_bounds
from explore_b.static.adaptive_models import weighted_median
from explore_b.static.adaptive_train import Example, features
from explore_b.static.scale_routing import descriptor


@dataclass
class Labels:
    x: np.ndarray
    cost: np.ndarray
    region: np.ndarray
    valid_cells: np.ndarray
    log_scale: np.ndarray
    examples: list
    fixed_loss: np.ndarray


def cell_ids(idx, shape, dataset):
    y, x = np.divmod(idx, shape[1])
    y0, y1, x0, x1 = crop_bounds(dataset, shape)
    if not ((y >= y0) & (y < y1) & (x >= x0) & (x < x1)).all():
        raise ValueError("Cached scoring coordinates lie outside the crop")
    return ((y - y0) * 4 // (y1 - y0)) * 4 + (x - x0) * 4 // (x1 - x0)


def candidate_cost(pred, gt, bank, limit, cells):
    count = np.bincount(cells, minlength=16)
    valid = count >= 32
    errors = np.stack([np.abs(np.clip(pred * s, .001, limit) - gt) / gt for s in bank])
    regional = np.stack([np.bincount(cells, weights=err, minlength=16) / np.maximum(count, 1)
                         for err in errors], axis=1)
    return errors.mean(axis=1), regional, valid


def scalar_curve(pred, gt, scales, limit):
    """Native, clipped AbsRel at many scales via weighted prefix sums."""
    r = pred / gt
    order = np.argsort(gt / pred)
    ratio = (gt / pred)[order]
    below = np.searchsorted(ratio, scales, side="right")
    total = np.r_[0., np.cumsum(r[order])]
    loss = scales * (2 * total[below] - total[-1]) + len(pred) - 2 * below
    order = np.argsort(pred)
    p = pred[order]
    weight = np.r_[0., np.cumsum(1 / gt[order])]
    relative = np.r_[0., np.cumsum(r[order])]
    low = np.searchsorted(p, .001 / scales)
    high = np.searchsorted(p, limit / scales, side="right")
    loss -= .001 * weight[low] - scales * relative[low]
    loss -= scales * (relative[-1] - relative[high]) - limit * (weight[-1] - weight[high])
    return np.maximum(loss / len(p), 0.)


def load_labels(source, dataset, split, rows, bank, limit, pixels, fixed_grid=None):
    rng = np.random.default_rng(2026)
    x, cost, local, valid, optimum, examples, fixed = [], [], [], [], [], [], []
    for row in rows:
        with np.load(cache_file(source, split, row), allow_pickle=False) as file:
            depth = file["depth"]
            idx = file["index"]
            gt = file["gt"].astype(np.float64)
            pred = depth.ravel()[idx].astype(np.float64)
            image_cost, regional, mask = candidate_cost(
                pred, gt, bank, limit, cell_ids(idx, depth.shape, dataset))
            cost.append(image_cost)
            local.append(regional)
            valid.append(mask)
            x.append(descriptor(file))
            if split == "train":
                s = weighted_median(gt / pred, pred / gt)
                optimum.append(np.log(np.clip(s, min(bank), max(bank))))
            if fixed_grid is not None:
                fixed.append(scalar_curve(pred, gt, fixed_grid, limit))
            if pixels is not None and len(gt) > pixels:
                keep = rng.choice(len(gt), size=pixels, replace=False)
                gt, pred, idx = gt[keep], pred[keep], idx[keep]
            examples.append(Example(features(file), torch.from_numpy(pred.astype(np.float32)),
                                    torch.from_numpy(gt.astype(np.float32)),
                                    torch.from_numpy(idx), depth.shape))
    return Labels(np.asarray(x), np.asarray(cost), np.asarray(local), np.asarray(valid),
                  np.asarray(optimum), examples, np.asarray(fixed))


def crop_cells_for_head(native_hw, dataset, device):
    """Sample a field at the centers of the native crop's 16 regional targets."""
    native_h, native_w = torch.tensor(native_hw, device=device).unbind(dim=1)
    bounds = torch.tensor([crop_bounds(dataset, shape) for shape in native_hw],
                          dtype=torch.float32, device=device)
    y0, y1, x0, x1 = bounds.unbind(dim=1)
    q = (torch.arange(4, device=device) + .5) / 4
    ys = ((y1 - y0)[:, None] * q + y0[:, None]) * 2 / native_h[:, None] - 1
    xs = ((x1 - x0)[:, None] * q + x0[:, None]) * 2 / native_w[:, None] - 1
    return torch.stack((xs[:, None, :].expand(-1, 4, -1),
                        ys[:, :, None].expand(-1, -1, 4)), dim=-1)
