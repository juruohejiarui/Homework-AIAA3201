"""Profile the actual training and evaluation execution paths before long runs."""
from collections import defaultdict
import os
from pathlib import Path
import stat
import subprocess
import random
import time

import numpy as np

from depth_project.io import write_json
from explore_b.video.experiment_eval import score_batches
from explore_b.video.experiment_progress import progress, scalars
from explore_b.video.experiment_routes import ROUTES, Suppliers, evict, ordered, train_ratios
from explore_b.video.experiment_train import chunks, monitoring


def backing_devices(paths):
    devices = set()
    for path in paths:
        try:
            source = subprocess.check_output(["findmnt", "-n", "-T", str(path), "-o", "SOURCE"],
                                             text=True, stderr=subprocess.DEVNULL).strip()
            info = Path(source).stat()
            if stat.S_ISBLK(info.st_mode):
                devices.add(Path(f"/sys/dev/block/{os.major(info.st_rdev)}:{os.minor(info.st_rdev)}/stat"))
        except (OSError, subprocess.CalledProcessError):
            # tmpfs and some network mounts have no local block counters.
            continue
    return devices


def volume_bytes(devices):
    values = {}
    for device in devices:
        try:
            values[device] = int(device.read_text().split()[2]) * 512
        except (OSError, IndexError, ValueError):
            continue
    return values


def volume_delta(started, ending):
    return sum(max(0, ending[device] - start) for device, start in started.items() if device in ending)


def take_disjoint(rows, take, seed):
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    selected, seen = [], set()
    for row in shuffled:
        keys = {row["previous_rgb"], row["current_rgb"], row["previous_gt"], row["gt"]} - {None}
        if not (keys & seen):
            seen.update(keys)
            selected.append(row)
            if len(selected) == take:
                return selected
    raise ValueError(f"Only {len(selected)} non-overlapping profile pairs found, expected {take}")


def take_windows(rows, rounds, count, mixed, seed):
    """Keep causal neighbours within a round and distinct source frames across rounds."""
    recordings = defaultdict(list)
    for row in rows:
        recordings[(row["sequence"], row["camera"])].append(row)
    rng = random.Random(seed)
    windows = []
    for recording in recordings.values():
        # The skipped item prevents a retained pair crossing two profile windows.
        windows.extend(recording[i:i + count] for i in range(0, len(recording) - count + 1, count + 1))
    rng.shuffle(windows)
    needed = rounds + (mixed + count - 1) // count
    if len(windows) < needed:
        raise ValueError("Insufficient distinct contiguous development windows")
    isolated = [row for window in windows[:rounds] for row in window]
    trial = [row for window in windows[rounds:needed] for row in window][:mixed]
    return isolated, trial


def average(rounds):
    metrics = defaultdict(list)
    for entries, count in rounds:
        for name in set().union(*entries):
            if name.startswith("peak") or name == "request_bytes":
                continue
            metrics[name].append(sum(item.get(name, 0.) for item in entries) / count)
    summary = {key: float(np.median(values)) for key, values in metrics.items()}
    for name in ("peak_allocated_bytes", "peak_reserved_bytes"):
        summary[name] = max(int(entry[name]) for entries, _ in rounds for entry in entries)
    return summary


def valid_cache_rows(rows, components):
    available = [all(path.is_file() for path, _ in components.bindings(row)) for row in rows]
    return [row for row, ok in zip(rows, available) if ok], float(np.mean(available))


def profile(rows, group, bundle, args, output, identity, writer=None):
    evaluate = args.phase == "evaluate"
    available = rows["dev" if evaluate else "train"]
    count = args.profile_pairs
    route_names = tuple(dict.fromkeys(args.routes))
    if any(name not in ROUTES for name in route_names):
        raise ValueError("Unknown profile route")
    seed = 90210 if evaluate else 32211
    if evaluate:
        pilot, mixed = take_windows(available, args.rounds, count, args.mixed_pairs, seed)
    else:
        pool = take_disjoint(available, count * args.rounds + args.mixed_pairs, seed)
        pilot, mixed = pool[:count * args.rounds], pool[count * args.rounds:]
    timings, cold_warm = {}, {}
    hit_rate = 0.
    for name in progress(route_names, desc=f"Profile {args.phase}", unit="route"):
        cold_rounds, warm_rounds, block_reads = [], [], []
        with Suppliers(args, {name: 1.}, bundle) as supply:
            components = supply.components[name]
            devices = backing_devices((args.cache_root, Path(pilot[0]["current_rgb"]).resolve()))
            candidates = pilot
            if name == "cache":
                eligible, hit_rate = valid_cache_rows(pilot, components)
                if not eligible:
                    print({"route": "cache", "status": "no eligible pairs"}, flush=True)
                    continue
                if hit_rate < 1 and evaluate:
                    print({"route": "cache", "status": "incomplete contiguous windows",
                           "cache_hit_fraction": hit_rate}, flush=True)
                    continue
                if hit_rate < 1:
                    extra, _ = valid_cache_rows(take_disjoint(available, len(pilot) * 2, seed + 1),
                                                components)
                    reserved = {row[key] for row in (*eligible, *mixed)
                                for key in ("current_rgb", "previous_rgb", "gt", "previous_gt")}
                    selected = eligible.copy()
                    for row in extra:
                        keys = {row[key] for key in ("current_rgb", "previous_rgb", "gt", "previous_gt")} - {None}
                        if not (keys & reserved):
                            selected.append(row)
                            reserved.update(keys)
                            if len(selected) == len(pilot):
                                break
                    if len(selected) != len(pilot):
                        raise ValueError("Insufficient distinct cache hits for an isolated route profile")
                    candidates = selected
            make = (lambda r: score_batches(r, args.batch_size)) if evaluate else (
                lambda r: chunks(r, args.microbatch))
            warmup = next(iter(make(candidates[:args.microbatch])))
            supply.execute(name, warmup, evaluate)
            for index, round_rows in enumerate(chunks(candidates, count), start=1):
                # Cold and immediately repeated warm measurements for each distinct workload.
                for row in progress(round_rows, desc=f"{name} cache eviction {index}/{args.rounds}",
                                    unit="pair", leave=False):
                    evict(row, components, name == "cache")
                components.clear()
                before = volume_bytes(devices)
                jobs = list(make(round_rows))
                cold = [supply.execute(name, job, evaluate)[1] for job in progress(
                    jobs, desc=f"{name} cold {index}/{args.rounds}", leave=False)]
                midway = volume_bytes(devices)
                warm = [supply.execute(name, job, evaluate)[1] for job in progress(
                    jobs, desc=f"{name} warm {index}/{args.rounds}", leave=False)]
                for temperature, observations in (("cold", cold), ("warm", warm)):
                    metrics = average([(observations, len(round_rows))])
                    scalars(writer, f"profile/{name}/{temperature}", metrics, index)
                after = volume_bytes(devices)
                block_reads.append((volume_delta(before, midway), volume_delta(midway, after)))
                cold_rounds.append((cold, len(round_rows)))
                warm_rounds.append((warm, len(round_rows)))
                scalars(writer, f"profile/{name}/block_bytes",
                        dict(zip(("cold", "warm"), block_reads[-1])), index)
        cold, warm = average(cold_rounds), average(warm_rounds)
        physical = sum(item["disk_bytes"] for entries, _ in cold_rounds for item in entries)
        physical += sum(item["disk_bytes"] for entries, _ in warm_rounds for item in entries)
        block_cold, block_warm = np.median(block_reads, axis=0) / count
        # FUSE reads can be charged to its daemon. Use the backing volume counter when
        # it distinguishes cold and warm rounds and the caller has no attributed reads.
        physical_per_pair = cold["disk_bytes"]
        if physical_per_pair <= warm["disk_bytes"] and block_cold > block_warm:
            cold["disk_bytes"] = float(block_cold)
            warm["disk_bytes"] = float(block_warm)
        disk_seconds = max(cold["seconds"] - warm["seconds"], 0.)
        read_difference = max(cold["disk_bytes"] - warm["disk_bytes"], 0.)
        cold["disk_bytes_per_second"] = read_difference / disk_seconds if disk_seconds else 0.
        timings[name] = cold
        cold_warm[name] = {"cold": cold, "warm": warm,
                           "physical_read_bytes": int(physical),
                           "block_device_read_bytes": [
                               {"cold": cold_bytes, "warm": warm_bytes} for cold_bytes, warm_bytes in block_reads],
                           "cold_storage_verified": bool(read_difference > 0)}
    if not timings:
        raise ValueError("No routable profile batches")
    head = {}
    if evaluate:
        ratios = dict.fromkeys(timings, 1.)
        predicted = None
    else:
        # This is an in-memory timing step. Its optimizer state is never persisted.
        with Suppliers(args, {"cache": 1.}) as supply:
            effective = args.microbatch * args.grad_accum
            profile_rows = [row for row in pilot if supply.components["cache"].cache_available(row)][:effective]
            if len(profile_rows) < effective:
                raise ValueError("Profile requires an effective batch of cached frozen inputs to isolate head time")
            samples = [supply.execute("cache", batch)[0] for batch in chunks(profile_rows, args.microbatch)]
            group.update(iter(samples), 500, args.steps, effective)
            with monitoring(args.device) as head:
                for step in progress(range(501, 504), desc="Profile isolated heads", unit="step"):
                    group.update(iter(samples), step, args.steps, effective)
        head["pairs"] = effective * 3
        scalars(writer, "profile/isolated_head", head, 0)
        ratios, predicted = train_ratios(timings, head["seconds"] / head["pairs"], hit_rate)
        print({"ratios": ratios, "head_profile": head}, flush=True)
    eval_seconds = {key: value["seconds"] for key, value in timings.items()} if evaluate else None
    observed_peaks = defaultdict(int)
    with Suppliers(args, ratios, bundle, eval_seconds) as supply, monitoring(args.device) as mixed_stats:
        if evaluate:
            batches = list(score_batches(mixed, args.batch_size))
            with ordered(supply, batches, evaluation=True) as results:
                for _, stats, route in progress(results, desc="Profile mixed evaluation", total=len(batches)):
                    for name in ("peak_allocated_bytes", "peak_reserved_bytes"):
                        key = f"{route}_{name}"
                        observed_peaks[key] = max(observed_peaks[key], stats[name])
        else:
            effective = args.microbatch * args.grad_accum
            mixed = mixed[:len(mixed) // effective * effective]
            with ordered(supply, chunks(mixed, args.microbatch)) as results:
                for step in progress(range(len(mixed) // effective), desc="Profile mixed training", unit="step"):
                    group.update((next(results) for _ in range(args.grad_accum)), step + 510,
                                 args.steps, effective)
        mixed_stats.update(pairs=len(mixed), routes=dict(supply.used),
                           wait_p95_seconds=float(np.quantile(supply.wait_times, .95)))
    mixed_stats["peaks_by_route"] = dict(observed_peaks)
    mixed_stats["pairs_per_second"] = mixed_stats["pairs"] / mixed_stats["seconds"]
    result = {"identity": identity, "phase": args.phase, "routes": cold_warm, "ratios": ratios,
              "eval_seconds_per_pair": eval_seconds, "cache_hit_fraction": hit_rate,
              "isolated_head": head, "predicted_seconds_per_pair": predicted, "mixed": mixed_stats,
              "rounds": args.rounds, "pairs_per_round": args.profile_pairs}
    write_json(output, result)
    scalars(writer, "profile/mixed", mixed_stats, mixed_stats["pairs"])
    scalars(writer, "profile/route_weights", ratios, args.rounds)
    scalars(writer, "profile", {"cache_hit_fraction": hit_rate,
                                "predicted_seconds_per_pair": predicted}, args.rounds)
    return result


def profile_gates(frames, scale, args, output, identity, writer=None):
    """Measure frozen single-frame supply and verify it with the actual two gate updates."""
    from explore_b.video.experiment_data import to_device
    from explore_b.video.experiment_models import CostGate, GATES
    from explore_b.video.experiment_train import gate_optimizers, gate_update

    total = args.profile_pairs * args.rounds
    if len(frames) < total + args.mixed_pairs:
        raise ValueError("Not enough distinct training frames for the gate route profile")
    chosen = random.Random(32211).sample(frames, total + args.mixed_pairs)
    pilot, trial = chosen[:total], chosen[total:]
    measures, details = {}, {}
    hit_rate = 0.
    for route in progress(tuple(dict.fromkeys(args.routes)), desc="Profile gate supply", unit="route"):
        cold_rounds, warm_rounds = [], []
        with Suppliers(args, {route: 1.}, gate=True) as supply:
            components = supply.components[route]
            candidates = pilot
            if route == "cache":
                candidates = [item for item in pilot if components.cache.depth.binding(*item)[0].is_file()]
                hit_rate = len(candidates) / len(pilot)
                if not candidates:
                    continue
            # Initialize models or SSH outside the timing interval.
            supply.execute(route, candidates[:args.microbatch])
            devices = backing_devices((args.cache_root, Path(components.frame_key(*pilot[0])[0]).resolve()))
            for index, subset in enumerate(chunks(candidates, args.profile_pairs), 1):
                for item in subset:
                    evict(item, components, route == "cache", gate=True)
                components.clear()
                jobs = list(chunks(subset, args.microbatch))
                before = volume_bytes(devices)
                cold = [supply.execute(route, batch)[1] for batch in progress(
                    jobs, desc=f"Gate {route} cold {index}", leave=False)]
                midway = volume_bytes(devices)
                warm = [supply.execute(route, batch)[1] for batch in progress(
                    jobs, desc=f"Gate {route} warm {index}", leave=False)]
                after = volume_bytes(devices)
                observed = (volume_delta(before, midway), volume_delta(midway, after))
                attributed = tuple(sum(entry["disk_bytes"] for entry in group) for group in (cold, warm))
                if attributed[0] <= attributed[1] and observed[0] > observed[1]:
                    for group, count in zip((cold, warm), observed):
                        for entry in group:
                            entry["disk_bytes"] = count / len(group)
                cold_rounds.append((cold, len(subset)))
                warm_rounds.append((warm, len(subset)))
                scalars(writer, f"gate_profile/{route}/cold", average([cold_rounds[-1]]), index)
                scalars(writer, f"gate_profile/{route}/warm", average([warm_rounds[-1]]), index)
        cold, warm = average(cold_rounds), average(warm_rounds)
        slow = max(cold["seconds"] - warm["seconds"], 0.)
        disk_delta = max(cold["disk_bytes"] - warm["disk_bytes"], 0.)
        cold["disk_bytes_per_second"] = disk_delta / slow if slow else 0.
        measures[route] = cold
        details[route] = {"cold": cold, "warm": warm, "cold_storage_verified": disk_delta > 0}
    if not measures:
        raise ValueError("No routable gate frames")
    reference = "cache" if "cache" in measures else next(iter(measures))
    with Suppliers(args, {reference: 1.}, gate=True) as supply:
        samples = pilot
        if reference == "cache" and hit_rate < 1.:
            reader = supply.components["cache"]
            samples = [item for item in pilot if reader.cache.depth.binding(*item)[0].is_file()]
        inputs = to_device(supply.execute(reference, samples[:args.microbatch])[0], args.device)
    models = {kind: CostGate(kind, scale["candidate_bank"]).to(args.device) for kind in GATES}
    optimizers = gate_optimizers(models, args.lr)
    gate_update(models, optimizers, inputs)
    with monitoring(args.device) as head:
        for _ in range(3):
            gate_update(models, optimizers, inputs)
    # Keep every requested, measured supplier active; let the measurements choose the balance.
    floor = {key: min(.08, hit_rate) if key == "cache" else .08 for key in measures}
    ratios, predicted = train_ratios(measures, head["seconds"] / (3 * len(inputs["depth"])),
                                     hit_rate, minimum=floor)

    def verify(weights):
        with Suppliers(args, weights, gate=True) as supply:
            # Exclude stream startup from steady-state throughput.
            for name, weight in weights.items():
                if weight > 0:
                    supply.execute(name, samples[:args.microbatch] if name == "cache" else pilot[:args.microbatch])
            counts = supply.used.copy()
            with monitoring(args.device) as timing, ordered(supply, chunks(trial, args.microbatch)) as stream:
                for batch in progress(stream, desc="Gate mixed verification",
                                      total=(len(trial) + args.microbatch - 1) // args.microbatch):
                    gate_update(models, optimizers, to_device(batch, args.device))
            timing.update(frames_per_second=len(trial) / timing["seconds"], routes=dict(supply.used - counts),
                          wait_p95_seconds=float(np.quantile(supply.wait_times, .95)))
        return timing

    def clear_trial_cache():
        with Suppliers(args, {"cache": 1.}, gate=True) as supply:
            for item in trial:
                evict(item, supply.components["cache"], True, gate=True)

    clear_trial_cache()
    mixed = verify(ratios)
    baseline = None
    if hit_rate == 1. and any(ratios.get(key, 0) > 0 for key in ("local", "dgx")):
        clear_trial_cache()
        baseline = verify({"cache": 1.})
    result = {"identity": identity, "phase": "gates", "routes": details, "ratios": ratios,
              "predicted_seconds_per_frame": predicted, "mixed": mixed, "cache_only": baseline,
              "cache_hit_fraction": hit_rate}
    write_json(output, result)
    scalars(writer, "gate_profile/mixed", mixed, len(trial))
    if baseline is not None:
        scalars(writer, "gate_profile/cache_only", baseline, len(trial))
    return result
