"""Launch the independent stages of the NYU H5 / TUM video fusion experiment."""
import argparse
from copy import copy
from math import ceil
from pathlib import Path
import random

import numpy as np
import torch

from depth_project.io import file_hash, read_json
from depth_project.paths import PROJECT
from explore_b.video.component_cache import ACTIVE_ROOT, CONFIG, exclusive, fingerprint
from explore_b.video.experiment_data import Components, provenance, splits, unique_frames
from explore_b.video.experiment_eval import evaluate
from explore_b.video.experiment_low_capacity import evaluate_low_capacity_seeds, fusion_gate_artifacts, run_low_capacity
from explore_b.video.experiment_profile import profile, profile_gates
from explore_b.video.experiment_progress import tensorboard
from explore_b.video.experiment_residual import RUN_DIR, fit_residual
from explore_b.video.experiment_routes import ROUTES, Suppliers
from explore_b.video.experiment_scale import log_result, run_scale
from explore_b.video.experiment_train import FUSION_SAMPLING, FusionGroup, calibration_bank, fit_gates, freeze_gates, load, train_fusion
from explore_b.video.experiment_worker import setup_precision

DEFAULTS = PROJECT / "configs/explore_b/video_training.json"

# Checkpoint recipe for the original FP32 pipeline. Bump when experiment semantics change.
# The DGX handshake separately checks the current worker source bundle.
RECIPE = "52758012c107097fa56d4f5a75083cc8059dccad295dd84da9c544d0b9ba313d"


def route_values(value):
    try:
        result = {name: float(weight) for name, weight in (item.split("=") for item in value.split(","))}
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use cache=0.4,local=0.1,dgx=0.5") from exc
    if not result or any(key not in ROUTES or not np.isfinite(v) or v < 0 for key, v in result.items()):
        raise argparse.ArgumentTypeError("Expected nonnegative weight for cache, local, or dgx")
    total = sum(result.values())
    if total <= 0:
        raise argparse.ArgumentTypeError("At least one route must be enabled")
    return {key: weight / total for key, weight in result.items()}


def parser():
    defaults = read_json(DEFAULTS)
    protocol = read_json(CONFIG)
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="phase_command", required=True)
    for name in ("fit-scale", "fit-gates", "fit-residual", "fit-low-capacity-gate", "evaluate-low-capacity-gates", "profile", "train", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", choices=protocol["datasets"], required=True)
        p.add_argument("--manifest", type=Path, default=PROJECT / protocol["manifest"])
        p.add_argument("--output-root", type=Path, default=PROJECT / "outputs/explore_b/video_fusion")
        p.add_argument("--cache-root", type=Path, default=ACTIVE_ROOT)
        p.add_argument("--weights", type=Path, default=PROJECT / protocol["weights"])
        p.set_defaults(depth_limits=defaults["depth_limits"], config=defaults)
        if name == "fit-scale":
            continue
        p.add_argument("--seed", type=int, choices=defaults["seeds"], required=True)
        p.add_argument("--device", type=torch.device, default=torch.device("cuda:0"))
        p.add_argument("--resume", action="store_true")
        if name in ("fit-gates", "fit-residual", "fit-low-capacity-gate", "profile", "train"):
            p.add_argument("--microbatch", type=int, default=defaults["microbatch"])
            if name == "fit-low-capacity-gate":
                p.set_defaults(lr=1e-3)
            else:
                lr_key = {"fit-residual": "residual_lr", "fit-gates": "gate_lr"}.get(name, "lr")
                p.add_argument("--lr", type=float, default=defaults[lr_key])
        if name in ("fit-gates", "fit-residual"):
            p.add_argument("--epochs", type=int, default=defaults["gate_epochs"])
        if name in ("fit-low-capacity-gate", "evaluate-low-capacity-gates", "profile", "train", "evaluate"):
            p.add_argument("--experiment-root", type=Path,
                           default=PROJECT / "outputs/explore_b/video_calibration_low_capacity")
        if name == "fit-low-capacity-gate":
            p.add_argument("--max-strength", type=float, choices=(1., 2.), default=1.)
            p.add_argument("--defer-heldout", action="store_true")
        p.add_argument("--batch-size", type=int, default=defaults["eval_batch_size"])
        p.add_argument("--prefetch", type=int, default=defaults["prefetch"])
        p.add_argument("--bootstrap", type=int, default=2000)
        p.add_argument("--dgx", default=defaults["dgx"])
        p.add_argument("--remote-project", default="/home/hjr/Documents/Projects/Homework-AIAA3201/Proj")
        p.add_argument("--remote-python", default="/home/hjr/miniconda3/envs/aiaa3201/bin/python")
        p.add_argument("--remote-weights", default=protocol["weights"])
        p.add_argument("--remote-device", default="cuda:0")
        p.add_argument("--remote-timeout", type=float, default=120)
        p.add_argument("--route-weights", type=route_values)
        if name in ("profile", "train"):
            budget = p.add_mutually_exclusive_group()
            budget.add_argument("--epochs", type=int, default=defaults["fusion_epochs"],
                                help="Training epochs measured in dataset-sized sampling budgets")
            budget.add_argument("--steps", type=int, help="Override the number of optimizer updates")
            p.add_argument("--grad-accum", type=int)
            p.add_argument("--validate-every", type=int, default=defaults["validate_every"])
            p.add_argument("--save-every", type=int, default=defaults["save_every"])
        if name == "profile":
            p.add_argument("--phase", choices=("gates", "train", "evaluate"), required=True)
        if name in ("fit-gates", "fit-residual", "fit-low-capacity-gate", "profile"):
            p.add_argument("--routes", choices=ROUTES, nargs="+")
            p.add_argument("--rounds", type=int)
            p.add_argument("--profile-pairs", type=int, help="Pairs per round, or frames for gate profiling")
            p.add_argument("--mixed-pairs", type=int, help="Pairs for verification, or frames for gates")
    return root


def checked_scale(path, identity):
    scale = read_json(path)
    if scale["identity"] != identity:
        raise ValueError(f"Scale recipe differs: {path}")
    return scale


def check_frozen(path, fields):
    state = load(path)
    if any(state["identity"].get(k) != value for k, value in fields.items()):
        raise ValueError(f"Frozen checkpoint recipe differs: {path}")
    return state


def route_identity(args, dataset):
    return {"dataset": dataset, "device": str(args.device),
            "gpu": torch.cuda.get_device_name(args.device) if args.device.type == "cuda" else "cpu",
            "cache_root": str(args.cache_root.resolve()),
            "dgx": args.dgx, "dgx_device": args.remote_device, "prefetch": args.prefetch}


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    name = args.phase_command
    setup_precision()
    # Large per-pair kernels use CUDA. Avoid launching every CPU core on tensor collation.
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    dataset = args.output_root / args.dataset
    scale_path = dataset / "scales.json"
    args.device = getattr(args, "device", torch.device("cpu"))
    if args.device.type == "cuda":
        if not torch.cuda.is_available():
            cli.error("CUDA unavailable for this stage; select --device cpu for cache-only diagnostics")
        torch.cuda.set_device(args.device)
    components = Components(args.cache_root, args.weights, args.depth_limits, args.device)
    identity = {"dataset": args.dataset, **provenance(args.manifest, components),
                "precision": "float32", "tf32": False, "code": RECIPE}
    rows = splits(args.manifest, args.dataset)
    if name == "fit-scale":
        with exclusive(dataset / ".scale.lock"), tensorboard(args, name) as writer:
            result = (checked_scale(scale_path, identity) if scale_path.exists() else
                      run_scale(unique_frames(rows["train"]), unique_frames(rows["dev"]), components,
                                identity, scale_path, writer=writer))
            log_result(writer, result)
        print({k: v for k, v in result.items() if k != "identity"}, flush=True)
        return

    for option in ("microbatch", "batch_size", "prefetch", "epochs", "steps", "save_every",
                   "validate_every", "profile_pairs", "mixed_pairs", "rounds", "bootstrap"):
        value = getattr(args, option, None)
        if value is not None and value < 1:
            cli.error(f"--{option.replace('_', '-')} must be positive")
    if not np.isfinite(getattr(args, "lr", 1.)) or getattr(args, "lr", 1.) <= 0:
        cli.error("--lr must be finite and positive")
    gate_phase = name in ("fit-gates", "fit-residual", "fit-low-capacity-gate") or (name == "profile" and args.phase == "gates")
    if name in ("fit-gates", "fit-residual", "fit-low-capacity-gate", "profile"):
        args.routes = args.routes or (ROUTES if args.device.type == "cuda" else ("cache",))
        args.rounds = args.rounds or (2 if gate_phase else 3)
        args.profile_pairs = args.profile_pairs or (32 if gate_phase else 128)
        args.mixed_pairs = args.mixed_pairs or (128 if gate_phase else 256)
    if name in ("profile", "train") and not gate_phase:
        if args.grad_accum is None:
            args.grad_accum = 1 if args.microbatch == 16 else args.config["grad_accum"]
        if args.grad_accum < 1:
            cli.error("--grad-accum must be positive")
        batch = args.microbatch * args.grad_accum
        steps_per_epoch = ceil(len(rows["train"]) / batch)
        if args.steps is None:
            args.steps = args.epochs * steps_per_epoch
        if name == "train":
            print({"dataset": args.dataset, "train_pairs": len(rows["train"]),
                   "effective_batch": batch, "steps_per_epoch": steps_per_epoch,
                   "optimizer_steps": args.steps}, flush=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    group_path = dataset / f"seed_{args.seed}"
    fusion_path = group_path / "fusion_frozen.pt"
    scale = checked_scale(scale_path, identity)
    shared = {"protocol": identity, "scale": file_hash(scale_path), "seed": args.seed}
    if name == "evaluate-low-capacity-gates":
        evaluate_low_capacity_seeds(rows, args, shared, scale, components, exclusive)
        return
    if gate_phase:
        train_frames = unique_frames(rows["train"])
        route_id = {"protocol": identity, **route_identity(args, args.dataset), "batch": args.microbatch,
                    "routes": list(args.routes), "supplier": "single_frame_v2"}
        profile_path = dataset / "profiles" / f"gates-{fingerprint(route_id)[:16]}.json"
        if name == "profile" or (args.route_weights is None and not profile_path.exists()):
            if "local" in args.routes and args.device.type != "cuda":
                cli.error("The local online route requires CUDA")
            with exclusive(profile_path.with_suffix(".lock")), tensorboard(args, "profile-gates") as writer:
                result = profile_gates(train_frames, scale, args, profile_path, route_id, writer)
            print({"gate_profile": str(profile_path), "ratios": result["ratios"], "mixed": result["mixed"],
                   "cache_only": result["cache_only"]},
                  flush=True)
            if name == "profile":
                return
        ratios = args.route_weights or read_json(profile_path)["ratios"]
        if ratios.get("local", 0) > 0 and args.device.type != "cuda":
            cli.error("The local online route requires CUDA")
        if name == "fit-low-capacity-gate":
            log_args = copy(args)
            log_args.output_root = args.experiment_root
            gate_root = args.experiment_root / args.dataset / f"seed_{args.seed}"
            if args.max_strength == 2.:
                if not (gate_root / "fit_state.pt").is_file():
                    cli.error("Fit the ordinary variant for this seed before selecting amplified strengths")
                gate_root = gate_root / "amplified"
            with (exclusive(gate_root / ".fit.lock"), tensorboard(log_args, name) as writer,
                  Suppliers(args, ratios, gate=True) as suppliers):
                run_low_capacity(rows, gate_root, args, shared, scale, components, suppliers, writer)
            return
        gate_identity = dict(shared, lr=args.lr, epochs=args.epochs, batch=args.microbatch)
        gate_root = group_path / RUN_DIR if name == "fit-residual" else group_path
        with (exclusive(gate_root / ".gates.lock"), tensorboard(args, name) as writer,
              Suppliers(args, ratios, gate=True) as suppliers):
            print({"gate_supply": ratios}, flush=True)
            dev_frames = unique_frames(rows["dev"])
            if name == "fit-residual":
                fit_residual(train_frames, dev_frames, components, scale, args, gate_identity,
                             gate_root, writer, suppliers)
            else:
                fit_gates(train_frames, dev_frames, components, scale, args, gate_identity,
                          gate_root, writer=writer, suppliers=suppliers)
        return
    gate_root = args.experiment_root / args.dataset / f"seed_{args.seed}"
    if not all((gate_root / name).is_file() for name in ("low_capacity_gate.pt", "fit_state.pt")):
        cli.error(f"Missing low-capacity checkpoints in {gate_root}; run fit-low-capacity-gate first")
    gate_state = fusion_gate_artifacts(gate_root, shared)
    shared["gates"] = {name: file_hash(gate_root / name) for name in ("low_capacity_gate.pt", "fit_state.pt")}
    print({"frozen_gate_source": str(gate_root),
           "strengths": {name: artifact["strength"] for name, artifact in gate_state.items()}}, flush=True)
    evaluation = name == "evaluate" or (name == "profile" and args.phase == "evaluate")
    phase = "evaluate" if evaluation else "train"
    profile_identity = {"protocol": identity, **route_identity(args, args.dataset), "gate_family": "low_capacity",
                        **({"batch_size": args.batch_size} if evaluation else
                           {"microbatch": args.microbatch, "grad_accum": args.grad_accum,
                            "supplier": "recording_batches_v2"})}
    profile_path = dataset / "profiles" / f"{phase}-{fingerprint(profile_identity)[:16]}.json"
    bundle, group = None, None
    if evaluation:
        frozen = check_frozen(fusion_path, shared)
        bundle = (scale, gate_state, frozen["models"])
    else:
        gates = freeze_gates(scale, gate_state, args.device)
        group = FusionGroup(calibration_bank(scale, gates), args.device, args.lr)
    if name == "profile":
        if "local" in args.routes and args.device.type != "cuda":
            cli.error("The local online route requires CUDA; use --routes cache for a CPU check")
        if not evaluation and args.mixed_pairs < args.microbatch * args.grad_accum:
            cli.error("--mixed-pairs must include at least one effective batch")
        with exclusive(profile_path.with_suffix(".lock")), tensorboard(args, f"profile-{phase}") as writer:
            result = profile(rows, group, bundle, args, profile_path, profile_identity, writer=writer)
        print({"profile": str(profile_path), "ratios": result["ratios"], "mixed": result["mixed"]}, flush=True)
        return

    receipt = read_json(profile_path) if profile_path.is_file() else None
    ratios = args.route_weights or (receipt["ratios"] if receipt else None)
    if ratios is None:
        cli.error(f"Missing {phase} profile {profile_path}; run profile or specify --route-weights")
    if ratios.get("local", 0) > 0 and args.device.type != "cuda":
        cli.error("The local online route requires CUDA")
    timings = receipt["eval_seconds_per_pair"] if evaluation and receipt and args.route_weights is None else None
    schedule = {"weights": ratios, "eval_seconds_per_pair": timings,
                "devices": route_identity(args, args.dataset)}
    with Suppliers(args, ratios, bundle, timings) as suppliers:
        if evaluation:
            evaluation_identity = dict(shared, fusion=file_hash(fusion_path), batch=args.batch_size,
                                       bootstrap=args.bootstrap, schedule=schedule)
            eval_root = group_path / "held_out" / fingerprint(evaluation_identity)[:16]
            with exclusive(eval_root / ".evaluation.lock"), tensorboard(args, name) as writer:
                evaluate(rows["test"], suppliers, args, eval_root, evaluation_identity, writer=writer)
            print({"summary": str(eval_root / "summary.json")}, flush=True)
        else:
            training_identity = dict(shared, sampling=FUSION_SAMPLING, metrics="frame_depth_metrics_v1",
                                     lr=args.lr, microbatch=args.microbatch,
                                     grad_accum=args.grad_accum, steps=args.steps,
                                     validate_every=args.validate_every, save_every=args.save_every)
            # Record each invocation's routing. Batch sampling and optimizer state are route-independent.
            with exclusive(group_path / ".fusion.lock"), tensorboard(args, name) as writer:
                from depth_project.io import write_json
                write_json(group_path / "training_routes" / f"{fingerprint(schedule)[:16]}.json", schedule)
                train_fusion(rows, group, suppliers, args, training_identity, group_path, writer=writer)


if __name__ == "__main__":
    main()
