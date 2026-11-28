"""Test whether direction-aware calibration beats a constant with the same strength."""

import cv2
import numpy as np
from scipy.stats import rankdata

from explore_b.static.adaptive_eval import paired_ci, resampling


def descriptor(f):
    rgb = f["rgb"].astype(np.float64) / 255
    depth = f["log_depth"]
    uncertainty = f["log_uncertainty"]
    channels = [*rgb.transpose(2, 0, 1), depth, uncertainty]
    pooled = [cv2.resize(a, (4, 4), interpolation=cv2.INTER_AREA).ravel() for a in channels]
    percentiles = [np.quantile(a, [.05, .25, .5, .75, .95]) for a in channels]
    return np.concatenate([*percentiles, *pooled])


def calibration_error(p, gt, scales, limit):
    return np.fromiter((np.mean(np.abs(np.clip(p * s, .001, limit) - gt) / gt)
                        for s in scales), dtype=np.float64, count=len(scales))


def load_split(source, split, items, scales, limit, constants):
    x, errors, baselines = [], [], {name: [] for name in constants}
    for row in items:
        with np.load(cache_file(source, split, row), allow_pickle=False) as file:
            x.append(descriptor(file))
            p = file["depth"].ravel()[file["index"]].astype(np.float64)
            gt = file["gt"].astype(np.float64)
            losses = calibration_error(p, gt, scales, limit)
            errors.append(losses)
            if constants:
                extra = calibration_error(p, gt, list(constants.values()), limit)
                for name, loss in zip(constants, extra, strict=True):
                    baselines[name].append(loss)
    return np.asarray(x), np.asarray(errors), baselines


def fit_ridge(x, y, penalty):
    location, width = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-5)
    x = (x - location) / width
    center = y.mean(axis=0)
    matrix = x.T @ x
    matrix.flat[::len(matrix) + 1] += len(x) * penalty
    beta = np.linalg.solve(matrix, x.T @ (y - center))
    return dict(location=location.tolist(), width=width.tolist(), center=center.tolist(),
                beta=beta.tolist())


def predict(model, x):
    return (x - model["location"]) / model["width"] @ np.asarray(model["beta"]) + model["center"]


def auc(actual, prediction):
    positive = int(actual.sum())
    negative = len(actual) - positive
    if not positive or not negative:
        return None
    return float((rankdata(prediction)[actual].sum() - positive * (positive + 1) / 2)
                 / (positive * negative))


def evaluate_router(actual, predicted, threshold):
    action = (predicted + (np.arange(predicted.shape[1]) != 0) * threshold).argmin(axis=1)
    return actual[np.arange(len(action)), action], action


def brief(loss, raw):
    delta = np.asarray(loss) - raw
    return {"abs_rel": float(np.mean(loss)), "worse_rate": float(np.mean(delta > 0)),
            "p95_delta": float(np.quantile(delta, .95))}


def paired(score, ref, raw, groups):
    rows = lambda x: [{"abs_rel": float(v)} for v in x]
    return paired_ci(rows(score), rows(ref), rows(raw), groups)
