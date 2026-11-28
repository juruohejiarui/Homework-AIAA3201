"""Independent gate fitting and shared-input training for one dataset/seed."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from heapq import heapify, heappop, heappush
from itertools import islice
import math
import random
import time

import torch

from depth_project.io import write_json
from explore_b.video.experiment_data import collate, to_device
from explore_b.video.experiment_progress import progress, scalars
from explore_b.video.experiment_models import (
    ARCHITECTURES, DEPTH_METRICS, GATES, CostGate, CorrectedGuided, abs_rel, depth_metrics,
    fusion_loss, prepare,
)


def save(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


@contextmanager
def monitoring(device):
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    result = {}
    yield result
    if cuda:
        torch.cuda.synchronize(device)
    result.update(seconds=time.perf_counter() - start,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else 0,
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if cuda else 0)


def chunks(values, size):
    for offset in range(0, len(values), size):
        yield values[offset:offset + size]


def background_batches(items, reader, batch):
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = None
        for group in chunks(items, batch):
            ready = pending
            pending = pool.submit(lambda entries: collate([reader(item) for item in entries]), group)
            if ready is not None:
                yield ready.result()
        if pending is not None:
            yield pending.result()


def freeze_gates(config, state, device):
    if set(state) == {"low_capacity_mean", "low_capacity_tail"}:
        from explore_b.video.experiment_low_capacity import frozen_gate

        return {name: frozen_gate(artifact, device) for name, artifact in state.items()}
    gates = {name: CostGate(name, config["candidate_bank"]).to(device) for name in GATES}
    for name, model in gates.items():
        model.load_state_dict(state[name])
        model.eval().requires_grad_(False)
    return gates


def gate_optimizers(models, lr, weight_decay=1e-4):
    return {key: torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            for key, model in models.items()}


def gate_update(models, optimizers, batch, clip=1., norms=None):
    losses = {}
    for name, model in models.items():
        optimizer = optimizers[name]
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(batch)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
        if norms is not None:
            norms[name].append(float(norm))
        optimizer.step()
        losses[name] = float(loss.detach())
    return losses


@contextmanager
def gate_batches(items, reader, size, suppliers, initial_pairs=0):
    if suppliers is None:
        yield background_batches(items, reader, size)
    else:
        from explore_b.video.experiment_routes import ordered

        with ordered(suppliers, chunks(items, size), initial_pairs) as batches:
            yield batches


def fit_gates(train, dev, components, scale, args, identity, root, writer=None, suppliers=None,
              models=None, optimization=None):
    """Fit the supplied single-frame heads, or both legacy candidate gates by default."""
    state_path, final_path = root / "gates_state.pt", root / "gates_frozen.pt"
    if final_path.is_file():
        raise FileExistsError(f"Frozen gates already exist: {final_path}")
    if models is None:
        # A cold route profile constructs temporary models before this fit.
        # Keep initialization identical whether that profile was run or reused.
        torch.manual_seed(args.seed)
        models = {name: CostGate(name, scale["candidate_bank"]) for name in GATES}
    models = {name: model.to(args.device) for name, model in models.items()}
    optimization = optimization or {}
    clip = optimization.get("gradient_clip", 1.)
    patience = optimization.get("early_stop_patience")
    optimizers = gate_optimizers(models, args.lr, optimization.get("weight_decay", 1e-4))
    schedulers = {}
    if optimization:
        schedulers = {name: torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=optimization["factor"],
            patience=optimization["scheduler_patience"], threshold=optimization["min_delta"],
            threshold_mode="abs", min_lr=optimization["min_lr"])
            for name, optimizer in optimizers.items()}
    best = {}
    start = 0
    if state_path.exists():
        if not args.resume:
            raise FileExistsError(f"Use --resume for {state_path}")
        state = load(state_path)
        # A gate's AdamW settings and sampling do not depend on the planned epoch count.
        if dict(state["identity"], epochs=args.epochs) != dict(identity, epochs=args.epochs):
            raise ValueError("Gate resume configuration differs")
        if state["epoch"] > args.epochs:
            raise ValueError(f"Gate checkpoint already exceeds the requested {args.epochs} epochs")
        for key in models:
            models[key].load_state_dict(state["models"][key])
            optimizers[key].load_state_dict(state["optimizers"][key])
            if schedulers:
                schedulers[key].load_state_dict(state["schedulers"][key])
        best, start = state["best"], state["epoch"]
    train_batches = math.ceil(len(train) / args.microbatch)
    dev_batches = math.ceil(len(dev) / args.microbatch)
    epochs = progress(range(start, args.epochs), desc="Fit gates", total=args.epochs,
                      initial=start, unit="epoch")
    for epoch in epochs:
        if patience is not None and best and all(epoch - record["epoch"] >= patience for record in best.values()):
            epochs.write(f"Early stop after epoch {epoch}: no improved checkpoint for {patience} epochs")
            break
        items = list(train)
        random.Random(args.seed + epoch).shuffle(items)
        totals = dict.fromkeys(models, 0.)
        norms = {name: [] for name in models} if optimization else None
        epoch_lrs = {name: opt.param_groups[0]["lr"] for name, opt in optimizers.items()}
        seen = 0
        train_started = time.perf_counter()
        routes_before = dict(suppliers.used) if suppliers is not None else {}
        size = args.microbatch
        with gate_batches(items, components.gate_frame, size, suppliers, epoch * len(train)) as stream:
            batches = progress(stream, desc=f"Gates train {epoch + 1}", total=train_batches, leave=False)
            for index, batch in enumerate(batches, 1):
                seen += len(batch["depth"])
                batch = to_device(batch, args.device)
                for name, loss in gate_update(models, optimizers, batch, clip=clip, norms=norms).items():
                    totals[name] += loss * len(batch["depth"])
                if index % 50 == 0 or index == train_batches:
                    step = epoch * train_batches + index
                    scalars(writer, "gate_train", {key: value / seen for key, value in totals.items()}, step)
                    if suppliers is not None:
                        scalars(writer, "gate_supply", {
                            "frames_per_second": seen / (time.perf_counter() - train_started),
                            "routes": {key: count - routes_before.get(key, 0)
                                       for key, count in suppliers.used.copy().items()},
                        }, step)
        train_seconds = time.perf_counter() - train_started
        with torch.no_grad(), gate_batches(dev, components.gate_frame, size, suppliers) as stream:
            sums = dict.fromkeys(models, 0.)
            valid_count = 0
            batches = progress(stream, desc=f"Gates validation {epoch + 1}", total=dev_batches, leave=False)
            for index, batch in enumerate(batches, 1):
                batch = to_device(batch, args.device)
                count = int((batch["gt"] > 0).flatten(1).any(1).sum())
                valid_count += count
                for name, model in models.items():
                    multiplier = model(batch["rgb"], batch["depth"])[0]
                    sums[name] += float(abs_rel(batch["depth"] * multiplier, batch["gt"]).sum())
                if valid_count and (index % 50 == 0 or index == dev_batches):
                    scalars(writer, "gate_validation_progress",
                            {key: value / valid_count for key, value in sums.items()},
                            epoch * dev_batches + index)
        if not valid_count:
            raise ValueError("No development frames with valid GT")
        metrics = {name: sums[name] / valid_count for name in models}
        for name, model in models.items():
            if name not in best or metrics[name] < best[name]["abs_rel"]:
                best[name] = {"abs_rel": metrics[name], "epoch": epoch + 1,
                              "model": cpu_state(model)}
        for name, scheduler in schedulers.items():
            scheduler.step(metrics[name])
        receipt = {"epoch": epoch + 1, "train_loss": {k: v / len(train) for k, v in totals.items()},
                   "dev_abs_rel": metrics, "dev_valid_count": valid_count,
                   "train_frames_per_second": len(train) / train_seconds}
        if norms is not None:
            receipt.update(lr=epoch_lrs, next_lr={name: opt.param_groups[0]["lr"] for name, opt in optimizers.items()},
                           gradient_norm_mean={name: sum(values) / len(values) for name, values in norms.items()},
                           gradient_clip_fraction={name: sum(v > clip for v in values) / len(values)
                                                   for name, values in norms.items()})
        write_json(root / "gate_epochs" / f"{epoch + 1:03}.json", receipt)
        scalars(writer, "gate_epoch", receipt, epoch + 1)
        epochs.set_postfix_str(" ".join(f"{key}={value:.4f}" for key, value in metrics.items()))
        epochs.write(str(receipt))
        save(state_path, {"identity": identity, "epoch": epoch + 1, "best": best,
                          "models": {key: model.state_dict() for key, model in models.items()},
                          "optimizers": {key: opt.state_dict() for key, opt in optimizers.items()},
                          "schedulers": {key: value.state_dict() for key, value in schedulers.items()}})
    save(final_path, {"identity": identity, "models": {key: v["model"] for key, v in best.items()},
                      "selection": {key: {k: v for k, v in item.items() if k != "model"}
                                    for key, item in best.items()}})


def cpu_state(model):
    return {key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()}


def calibration_bank(scale, gates):
    return {"raw": 1., **scale["scales"], **gates}


def model_key(branch, architecture):
    return f"{branch}/{architecture}"


def metric_series(metrics):
    return {name: {key: values[name] for key, values in metrics.items()} for name in DEPTH_METRICS}


class FusionGroup:
    def __init__(self, calibrations, device, lr):
        self.calibrations = calibrations
        self.device = device
        self.models = {model_key(branch, arch): CorrectedGuided(arch).to(device)
                       for branch in calibrations for arch in ARCHITECTURES}
        self.optimizers = {key: torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
                           for key, model in self.models.items()}
        self.lr = lr

    def restore(self, state):
        for key, model in self.models.items():
            model.load_state_dict(state["models"][key])
            self.optimizers[key].load_state_dict(state["optimizers"][key])

    def update(self, batches, step, total, effective_batch):
        lr = self.lr * (step / 500 if step <= 500 else
                        .5 * (1 + math.cos(math.pi * (step - 500) / max(total - 500, 1))))
        for optimizer in self.optimizers.values():
            optimizer.zero_grad(set_to_none=True)
            optimizer.param_groups[0]["lr"] = lr
        sums, scores = {}, {}
        valid_count = torch.zeros((), dtype=torch.int64, device=self.device)
        seen = 0
        for batch in batches:
            batch = to_device(batch, self.device)
            gt = batch["current_gt"]
            valid = gt > 0
            valid_count += valid.flatten(1).any(1).sum()
            seen += len(gt)
            for branch, calibration in self.calibrations.items():
                geometry = prepare(batch, calibration, backward=True)
                for arch in ARCHITECTURES:
                    key = model_key(branch, arch)
                    losses, prediction = fusion_loss(self.models[key], geometry, batch, step,
                                                     return_prediction=True)
                    loss = losses.sum() / effective_batch
                    loss.backward()
                    sums[key] = sums.get(key, 0) + loss.detach()
                    scores[key] = scores.get(key, 0) + depth_metrics(prediction, gt, valid).sum(0)
                del geometry
        if seen != effective_batch:
            raise ValueError(f"Expected {effective_batch} pairs, got {seen}")
        for key, optimizer in self.optimizers.items():
            torch.nn.utils.clip_grad_norm_(self.models[key].parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        return torch.stack(list(sums.values())), lr, torch.stack(list(scores.values())), valid_count

    @torch.no_grad()
    def validate(self, batches, ranked=None):
        # GroupNorm is mode-independent, so validation can stream across the frozen inputs once.
        scores = {}
        models = self.models
        if ranked is not None:
            models = {}
            for key, candidates in ranked.items():
                models[key] = []
                arch = key.split("/")[-1]
                for candidate in candidates:
                    model = CorrectedGuided(arch).to(self.device).eval()
                    model.load_state_dict(candidate["model"])
                    models[key].append(model)
        valid_count = 0
        for batch in batches:
            data = to_device(batch, self.device)
            gt = data["current_gt"]
            valid = gt > 0
            valid_count += int(valid.flatten(1).any(1).sum())
            for branch, calibration in self.calibrations.items():
                forward, _ = prepare(data, calibration)
                for arch in ARCHITECTURES:
                    key = model_key(branch, arch)
                    candidates = models[key] if ranked is not None else [models[key]]
                    errors = [depth_metrics(model(forward)["depth"], gt, valid).sum(0) for model in candidates]
                    scores[key] = scores.get(key, 0) + torch.stack(errors)
        if not valid_count:
            raise ValueError("No development frames with valid GT")
        return {key: [dict(zip(DEPTH_METRICS, values)) for values in (sums / valid_count).tolist()]
                for key, sums in scores.items()}


FUSION_SAMPLING = "shuffled_recording_batches_v1"


def epoch_batches(videos, rng, effective_batch):
    # Shuffle frames independently inside each recording. Prioritize longer remaining queues
    # so that long recordings spread across steps instead of accumulating at the epoch boundary.
    queues = {name: list(rows) for name, rows in videos.items()}
    for rows in queues.values():
        rng.shuffle(rows)
    heap = [(-len(rows), rng.random(), name) for name, rows in sorted(queues.items())]
    heapify(heap)
    batches = []
    while heap:
        batch = []
        while heap and len(batch) < effective_batch:
            count = min(len(heap), effective_batch - len(batch))
            # Every recording contributes at most one pair per round through this batch.
            recording_round = [heappop(heap)[2] for _ in range(count)]
            for name in recording_round:
                batch.append(queues[name].pop())
                if queues[name]:
                    heappush(heap, (-len(queues[name]), rng.random(), name))
        rng.shuffle(batch)
        batches.append(batch)
    # Keep the short batch at the epoch boundary, but shuffle the full updates.
    tail = batches.pop() if batches and len(batches[-1]) < effective_batch else None
    rng.shuffle(batches)
    if tail is not None:
        batches.append(tail)
    return batches


def sample_steps(rows, seed, start, steps, effective_batch, microbatch):
    videos = defaultdict(list)
    for row in rows:
        videos[row["sequence"]].append(row)
    steps_per_epoch = math.ceil(len(rows) / effective_batch)
    epoch, offset = divmod(start, steps_per_epoch)
    while start < steps:
        batches = epoch_batches(videos, random.Random(seed + epoch), effective_batch)
        for batch in islice(batches, offset, offset + steps - start):
            yield from chunks(batch, microbatch)
            start += 1
        epoch += 1
        offset = 0


def dev_subset(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["sequence"], row["camera"])].append(row)
    selected = []
    for group in groups.values():
        size = math.ceil(.1 * len(group))
        start = (len(group) - size) // 2
        selected.extend(group[start:start + size])
    return selected


def train_fusion(rows, group, routes, args, identity, root, writer=None):
    path, final = root / "fusion_state.pt", root / "fusion_frozen.pt"
    if final.exists():
        raise FileExistsError(f"Frozen fusion group already exists: {final}")
    start, ranked = 0, defaultdict(list)
    epoch_scores = torch.zeros((len(group.models), len(DEPTH_METRICS)), device=args.device)
    epoch_valid = torch.zeros((), dtype=torch.int64, device=args.device)
    if path.is_file():
        if not args.resume:
            raise FileExistsError(f"Use --resume for {path}")
        state = load(path)
        if identity != state["identity"]:
            raise ValueError("Fusion resume configuration differs")
        group.restore(state)
        start, ranked = state["step"], defaultdict(list, state["ranked"])
        epoch_scores.copy_(state["epoch_scores"])
        epoch_valid.copy_(state["epoch_valid"])
    effective = args.microbatch * args.grad_accum
    pair_count = len(rows["train"])
    steps_per_epoch = math.ceil(pair_count / effective)
    completed_epochs, offset = divmod(start, steps_per_epoch)
    initial_pairs = completed_epochs * pair_count + offset * effective
    seen_pairs = 0
    sampler = sample_steps(rows["train"], args.seed, start, args.steps, effective, args.microbatch)
    clock_start = time.perf_counter()
    invocation = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if args.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(args.device)
    from explore_b.video.experiment_routes import ordered
    with ordered(routes, sampler, initial_pairs) if start < args.steps else nullcontext(iter(())) as batches:
        steps = progress(range(start + 1, args.steps + 1), desc="Train fusion", total=args.steps,
                         initial=start, unit="step")
        for step in steps:
            epoch, offset = divmod(step - 1, steps_per_epoch)
            batch_size = min(effective, pair_count - offset * effective)
            num_microbatches = math.ceil(batch_size / args.microbatch)
            losses, lr, scores, valid = group.update((next(batches) for _ in range(num_microbatches)), step,
                                                     args.steps, batch_size)
            epoch_scores += scores
            epoch_valid += valid
            seen_pairs += batch_size
            if step % 50 == 0 or step in (start + 1, args.steps):
                receipt = {"step": step, "epoch": epoch + 1, "pairs_seen": initial_pairs + seen_pairs,
                           "lr": lr, "loss": dict(zip(group.models, losses.tolist())),
                           "pairs_per_second": seen_pairs / (time.perf_counter() - clock_start),
                           "routes": dict(routes.used)}
                if args.device.type == "cuda":
                    receipt.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(args.device),
                                   peak_reserved_bytes=torch.cuda.max_memory_reserved(args.device))
                if routes.wait_times:
                    waits = sorted(routes.wait_times)
                    receipt["wait_p95_seconds"] = waits[math.ceil(.95 * len(waits)) - 1]
                if int(valid):
                    metrics = {key: dict(zip(DEPTH_METRICS, values))
                               for key, values in zip(group.models, (scores / valid).tolist())}
                    receipt["metrics"] = metrics
                    scalars(writer, "fusion_train_batch", metric_series(metrics), step)
                write_json(root / "training_performance" / invocation / f"{step:06}.json", receipt)
                scalars(writer, "fusion_train", {key: value for key, value in receipt.items()
                                                if key != "metrics"}, step)
                steps.set_postfix(lr=f"{lr:.2g}", pairs_s=f"{receipt['pairs_per_second']:.1f}")
                steps.write(str(receipt))
            if (offset + 1 == steps_per_epoch or step == args.steps) and int(epoch_valid):
                metrics = {key: dict(zip(DEPTH_METRICS, values))
                           for key, values in zip(group.models, (epoch_scores / epoch_valid).tolist())}
                write_json(root / "fusion_train_epochs" / f"{epoch + 1:03}.json",
                           {"step": step, "valid_frames": int(epoch_valid), "metrics": metrics})
                scalars(writer, "fusion_train_epoch", metric_series(metrics), step)
                epoch_scores.zero_()
                epoch_valid.zero_()
            if step % args.validate_every == 0 or step == args.steps:
                with routes.suspend_prefetch():
                    subset = dev_subset(rows["dev"])
                    dev_inputs = routes.validation(chunks(subset, args.microbatch))
                    validation = group.validate(progress(
                        dev_inputs, desc=f"Fusion validation at {step}",
                        total=math.ceil(len(subset) / args.microbatch), leave=False))
                for key, values in validation.items():
                    current = {"step": step, "dev_subset_abs_rel": values[0]["abs_rel"]}
                    choices = ranked[key]
                    if len(choices) < 3 or current["dev_subset_abs_rel"] < choices[-1]["dev_subset_abs_rel"]:
                        choices.append(dict(current, model=cpu_state(group.models[key])))
                        choices.sort(key=lambda item: (item["dev_subset_abs_rel"], item["step"]))
                        del choices[3:]
                metrics = {key: value[0] for key, value in validation.items()}
                write_json(root / "fusion_validation" / f"{step:06}.json", metrics)
                scalars(writer, "fusion_validation", metric_series(metrics), step)
            if step % args.save_every == 0 or step == args.steps:
                save(path, {"identity": identity, "step": step, "ranked": dict(ranked),
                            "epoch_scores": epoch_scores.cpu(), "epoch_valid": epoch_valid.cpu(),
                            "models": {key: model.state_dict() for key, model in group.models.items()},
                            "optimizers": {key: opt.state_dict() for key, opt in group.optimizers.items()}})
    dev_inputs = routes.validation(chunks(rows["dev"], args.microbatch))
    validation = group.validate(progress(dev_inputs, desc="Select fusion checkpoints",
                                         total=math.ceil(len(rows["dev"]) / args.microbatch)), ranked)
    selection, frozen = {}, {}
    for key, errors in validation.items():
        index = min(range(len(errors)), key=lambda i: errors[i]["abs_rel"])
        chosen = ranked[key][index]
        selection[key] = {"step": chosen["step"], "dev_abs_rel": errors[index]["abs_rel"],
                          "dev_metrics": errors[index],
                          "full_dev_candidates": [{"step": item["step"], **error}
                                                  for item, error in zip(ranked[key], errors)]}
        frozen[key] = chosen["model"]
    save(final, {"identity": identity, "models": frozen, "selection": selection})
    write_json(root / "fusion_selection.json", selection)
    scalars(writer, "fusion_selected",
            metric_series({key: value["dev_metrics"] for key, value in selection.items()}), args.steps)
