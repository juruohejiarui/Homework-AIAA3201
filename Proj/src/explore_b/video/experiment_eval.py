"""Held-out scoring of causal two-frame predictions and paired uncertainty estimates."""
from collections import defaultdict
from dataclasses import fields
import time

import numpy as np
import torch

from depth_project.io import read_json, write_json
from explore_b.static.adaptive_eval import paired_ci, resampling
from explore_b.video.experiment_data import to_device
from explore_b.video.experiment_progress import progress, scalars
from explore_b.video.experiment_models import ARCHITECTURES, DEPTH_METRICS, CorrectedGuided, depth_metrics, prepare, temporal_error
from explore_b.video.experiment_train import calibration_bank, freeze_gates, model_key
from explore_b.video.inputs import assemble


def score_batches(rows, batch_size):
    recording = defaultdict(list)
    for i, row in enumerate(rows):
        recording[(row["sequence"], row["camera"])].append(i)
    for indices in recording.values():
        # Reserve room for the predecessor at a batch boundary.
        span = max(1, batch_size - 1)
        current = {rows[i]["current_id"]: i for i in indices}
        for offset in range(0, len(indices), span):
            selected = indices[offset:offset + span]
            positions = {index: pos for pos, index in enumerate(selected)}
            predecessors = []
            context = selected.copy()
            for index in selected:
                previous = current.get(rows[index]["previous_id"])
                if previous is None:
                    predecessors.append(-1)
                else:
                    if previous not in positions:
                        positions[previous] = len(context)
                        context.append(previous)
                    predecessors.append(positions[previous])
            yield [rows[i] for i in context], predecessors


class Scorer:
    def __init__(self, scale, gates, state, device):
        self.device = device
        self.calibrations = calibration_bank(scale, freeze_gates(scale, gates, device))
        self.models = {}
        for key, weights in state.items():
            model = CorrectedGuided(key.split("/")[-1]).to(device).eval()
            model.load_state_dict(weights)
            self.models[key] = model

    @torch.inference_mode()
    def score(self, batch, previous):
        data = to_device(batch, self.device)
        count = len(previous)
        patch = {key: value[:count] for key, value in data.items()}
        indices = torch.tensor(previous, device=self.device)
        gt = patch["current_gt"]
        result = {}
        for branch, calibration in self.calibrations.items():
            inputs, _ = prepare(data, calibration)
            primary = type(inputs)(**{
                field.name: value[:count] if isinstance(
                    value := getattr(inputs, field.name), torch.Tensor) else value
                for field in fields(inputs)})
            valid = gt > 0

            def record(name, prediction):
                current = prediction[:count]
                residual, mask = temporal_error(current, prediction[indices.clamp_min(0)], patch, primary)
                mask &= indices[:, None, None, None] >= 0
                temporal = torch.stack((
                    torch.where(mask, residual.abs(), 0).flatten(1).sum(1),
                    mask.flatten(1).sum(1), valid.flatten(1).sum(1),
                ), dim=1)
                result[name] = torch.cat((depth_metrics(current, gt, valid), temporal), dim=1).cpu().tolist()

            record(branch, inputs.current_depth)
            if branch == "raw":
                weight = .5 * inputs.availability
                record("farneback_rule", assemble(inputs, weight)["depth"])
            for arch in ARCHITECTURES:
                key = model_key(branch, arch)
                record(key, self.models[key](inputs)["depth"])
        return result


def report(rows, reps):
    keys = tuple(rows[0]["scores"])
    fields = (*DEPTH_METRICS, "temporal_sum", "temporal_pixels", "gt_pixels")
    scores = {key: [{**dict(zip(fields, row["scores"][key])), "group": row["group"],
                     "id": row["id"]} for row in rows] for key in keys}
    raw = scores["raw"]
    # Keep every pair in the coverage report, including pairs with no scorable current GT.
    usable = np.asarray([r["gt_pixels"] > 0 for r in raw])
    valid_raw = [r for r, keep in zip(raw, usable) if keep]
    if not valid_raw:
        raise ValueError("No ground truth in held-out test")
    boot = resampling(valid_raw, reps)
    result = {}
    for key, values in scores.items():
        array = np.asarray([[r[f] for f in fields] for r in values])
        means = array[usable, :3].mean(axis=0)
        temporal, temporal_count, gt_count = array[:, 3:].sum(axis=0)
        delta = array[usable, 0] - np.asarray([r["abs_rel"] for r in valid_raw])
        harmed = delta[delta > 0]
        matched = [r for r, keep in zip(values, usable) if keep]
        parent = scores["raw" if key == "farneback_rule" else key.split("/")[0]]
        parent = [r for r, keep in zip(parent, usable) if keep]
        result[key] = {**dict(zip(fields[:3], means.tolist())),
                       "scored_pairs": int(usable.sum()), "total_pairs": len(rows),
                       "worse_rate": float((delta > 0).mean()), "worse_005": float((delta > .005).mean()),
                       "p95_delta": float(np.quantile(delta, .95)),
                       "p95_harmed": float(np.quantile(harmed, .95)) if harmed.size else 0.,
                       "temporal_abs_log_gt_compensated": float(temporal / temporal_count) if temporal_count else None,
                       "temporal_pixels": int(temporal_count),
                       "temporal_coverage_of_current_gt": float(temporal_count / gt_count),
                       "bootstrap_vs_raw": paired_ci(matched, valid_raw, valid_raw, boot),
                       "bootstrap_vs_calibration": paired_ci(matched, parent, valid_raw, boot)}
    return result


def evaluate(rows, routes, args, root, identity, writer=None):
    from explore_b.video.experiment_routes import ordered

    work = list(score_batches(rows, args.batch_size))
    path = root / "identity.json"
    if path.exists() and read_json(path) != identity:
        raise ValueError(f"Evaluation identity differs: {path}")
    write_json(path, identity)
    results = []
    pending = []
    for index, job in enumerate(work):
        part = root / "batches" / f"{index:06}.json"
        if args.resume and part.is_file() and (root / "timings" / part.name).is_file():
            existing = read_json(part)
            if [row["id"] for row in existing] != [row["id"] for row in job[0][:len(job[1])]]:
                raise ValueError(f"Evaluation batch IDs changed: {part}")
            results.extend(existing)
        else:
            pending.append((index, job))
    started = time.perf_counter()
    with (ordered(routes, (job for _, job in pending), evaluation=True) as iterator,
          progress(desc="Evaluate held-out", total=len(rows), initial=len(results), unit="pair") as bar):
        for batch_index, ((index, (context, previous)), (scores, telemetry, route)) in enumerate(
                zip(pending, iterator, strict=True), 1):
            records = [{"id": row["id"], "group": row["group"], "recording": row["sequence"], "route": route,
                        "scores": {name: values[i] for name, values in scores.items()}}
                       for i, row in enumerate(context[:len(previous)])]
            results.extend(records)
            write_json(root / "timings" / f"{index:06}.json", dict(telemetry, route=route, pairs=len(records)))
            write_json(root / "batches" / f"{index:06}.json", records)
            bar.set_postfix_str(route, refresh=False)
            bar.update(len(records))
            if batch_index == 1 or batch_index % 50 == 0 or batch_index == len(pending):
                elapsed = time.perf_counter() - started
                scalars(writer, "eval_progress", {"completed_pairs": len(results),
                                                   "pairs_per_second": (len(results) - bar.initial) / elapsed},
                        len(results))
                scalars(writer, f"eval_batch/{route}", telemetry, len(results))
    by_id = {row["id"]: row for row in results}
    if len(by_id) != len(rows) or len(by_id) != len(results):
        raise ValueError("Held-out coverage is incomplete or duplicated")
    canonical = [by_id[row["id"]] for row in rows]
    metrics = report(canonical, args.bootstrap)
    times = [read_json(part) for part in (root / "timings").glob("*.json")]
    performance = {}
    for route in {item["route"] for item in times}:
        selected = [item for item in times if item["route"] == route]
        performance[route] = {"pairs": sum(item["pairs"] for item in selected),
                              "pairs_per_batch_second": sum(item["pairs"] for item in selected)
                              / sum(item["seconds"] for item in selected),
                              "peak_allocated_bytes": max(item["peak_allocated_bytes"] for item in selected),
                              "peak_reserved_bytes": max(item["peak_reserved_bytes"] for item in selected)}
    wall = time.perf_counter() - started
    completed = sum(len(job[1]) for _, job in pending)
    write_json(root / "summary.json", {"identity": identity, "metrics": metrics, "routes": performance,
                                       "resumed_pairs": len(rows) - completed,
                                       "this_invocation_seconds": wall,
                                       "this_invocation_pairs_per_second": completed / wall})
    scalars(writer, "eval_result", metrics, len(rows))
    scalars(writer, "eval_routes", performance, len(rows))
    return metrics
