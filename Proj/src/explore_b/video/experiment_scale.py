"""Three train-only global scales, with bounded memory for the exact FP32 median."""
import numpy as np

from depth_project.io import write_json
from explore_b.video.experiment_progress import progress, scalars

METHODS = ("median", "log_bias", "weighted_median")


def frame_relative(frame):
    prediction = frame["depth"].numpy()
    truth = frame["gt"].numpy()
    mask = frame["valid"].numpy() & (prediction > 0) & (truth > 0)
    return np.divide(truth[mask], prediction[mask])


def median_bin(histogram, target):
    cumulative = np.cumsum(histogram)
    index = int(np.searchsorted(cumulative, target, side="left"))
    return index, target - (cumulative[index - 1] if index else 0.)


def fit_scales(frames, wrap=lambda iterable, pass_index: iterable):
    def values(pass_index):
        for frame in wrap(frames(), pass_index):
            ratios = frame_relative(frame)
            if ratios.size:
                bits = ratios.view(np.uint32)
                weights = np.reciprocal(ratios.astype(np.float64)) / ratios.size
                yield ratios, bits, weights

    medians, logs, upward = [], [], []
    high = np.zeros(65536, np.float64)
    for ratios, bits, weights in values(1):
        medians.append(float(np.median(ratios)))
        logs.append(float(np.log(ratios).mean(dtype=np.float64)))
        order = np.argsort(ratios)
        cumulative = np.cumsum(weights[order])
        best = float(ratios[order[np.searchsorted(cumulative, cumulative[-1] / 2)]])
        if best > 1:
            upward.append(best)
        # Positive float32 bit patterns are ordered as unsigned integers.
        high += np.bincount(bits >> 16, weights, minlength=high.size)
    if not medians:
        raise ValueError("No valid train pixels for scale fitting")
    hi, residual = median_bin(high, high.sum() / 2)
    low = np.zeros_like(high)
    for _, bits, weights in values(2):
        selected = (bits >> 16) == hi
        low += np.bincount(bits[selected] & 65535, weights[selected], minlength=low.size)
    lo, _ = median_bin(low, min(residual, np.cumsum(low)[-1]))
    pooled = np.array((hi << 16) | lo, dtype=np.uint32).view(np.float32).item()
    scales = dict(zip(METHODS, (float(np.median(medians)), float(np.exp(np.mean(logs))), pooled)))
    return scales, min(1.25, float(np.median(upward))) if upward else 1., len(upward), len(medians)


def log_result(writer, result):
    scalars(writer, "scale", result["scales"], 0)
    scalars(writer, "validation", result["validation"], result["dev_frames"])


def run_scale(train, dev, components, identity, output, writer=None):
    def fitting_pass(frames, pass_index):
        stream = progress(frames, desc=f"Fit scales {pass_index}/2", total=len(train), unit="frame")
        for index, frame in enumerate(stream, 1):
            if index % 100 == 0 or index == len(train):
                scalars(writer, f"fit/pass_{pass_index}", {"frames": index}, index)
            yield frame

    scales, up, up_count, train_count = fit_scales(
        lambda: (components.gate_frame(item) for item in train), wrap=fitting_pass)
    bank = {"raw": 1., **scales}
    errors = {name: [] for name in bank}
    for index, item in enumerate(progress(dev, desc="Validate scales", unit="frame"), 1):
        ratio = frame_relative(components.gate_frame(item))
        if ratio.size:
            for name, scale in bank.items():
                errors[name].append(float(np.abs(scale / ratio - 1).mean(dtype=np.float64)))
        if index % 100 == 0 or index == len(dev):
            scalars(writer, "validation_progress", {"frames": index}, index)
    if not errors["raw"]:
        raise ValueError("No valid development pixels")
    raw = np.asarray(errors["raw"])
    validation = {}
    for name, results in errors.items():
        delta = np.asarray(results) - raw
        worse = delta[delta > 0]
        validation[name] = {"abs_rel": float(np.mean(results)), "worse_rate": float(np.mean(delta > 0)),
                            "p95_harmed": float(np.quantile(worse, .95)) if worse.size else 0.}
    anchor = min(METHODS, key=lambda name: validation[name]["abs_rel"])
    result = {"identity": identity, "scales": scales, "candidate_bank": [1., scales[anchor], up],
              "anchor": anchor, "validation": validation, "up_count": up_count,
              "train_frames": train_count, "dev_frames": len(raw)}
    write_json(output, result)
    return result
