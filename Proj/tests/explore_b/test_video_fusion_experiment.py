from types import SimpleNamespace
import json

import numpy as np
import pytest
import torch

from explore_b.static.adaptive_models import weighted_median
from explore_b.video.experiment_eval import Scorer, report, score_batches
from explore_b.video.experiment_models import GATES, CorrectedGuided, fusion_loss, prepare
from explore_b.video.experiment_routes import train_ratios
from explore_b.video.experiment_scale import fit_scales
from explore_b.video.experiment_train import (
    FusionGroup, calibration_bank, fit_gates, freeze_gates, load, train_fusion,
)


def frame(value, truth):
    depth = torch.full((1, 16, 16), float(value))
    gt = torch.full_like(depth, truth)
    gt[:, :3, :3] = 0
    return {"rgb": torch.full((3, 16, 16), 128, dtype=torch.uint8),
            "depth": depth, "gt": gt, "valid": torch.ones_like(gt, dtype=torch.bool)}


def pair(size=2):
    images = [frame(2, 1.8), frame(2, 2.2)]
    data = {}
    for i, side in enumerate(("current", "previous")):
        for key in ("depth", "rgb", "gt"):
            data[f"{side}_{key}"] = images[i][key].repeat(size, 1, 1, 1)
        data["image_valid" if not i else "previous_image_valid"] = images[i]["valid"].repeat(size, 1, 1, 1)
    data["forward"] = torch.zeros(size, 2, 16, 16)
    data["backward"] = data["forward"].clone()
    return data


def test_bounded_memory_median_and_upward_bank():
    data = [frame(2, 1.), frame(1, 2.), frame(1, 1.1)]
    ratios = np.array([.5, 2., 1.1], np.float32)
    scales, up, up_count, count = fit_scales(lambda: iter(data))
    assert scales["weighted_median"] == weighted_median(ratios, 1 / ratios)
    assert np.isclose(scales["log_bias"], np.exp(np.log(ratios).mean()))
    assert up == 1.25 and up_count == 2 and count == 3


def test_two_frame_fallback_and_gradients():
    data = pair()
    data["previous_image_valid"][0] = False
    geometry = prepare(data, .9, backward=True)
    for arch in ("unet_guided", "residual_guided_unet"):
        model = CorrectedGuided(arch)
        prediction = model(geometry[0])["depth"]
        assert torch.equal(prediction[0], data["current_depth"][0] * .9)
        loss = fusion_loss(model, geometry, data, 500).mean()
        loss.backward()
        assert torch.isfinite(loss)
        assert model.network.head.weight.grad.abs().sum() > 0


def test_low_capacity_gates_use_each_frames_valid_canvas():
    from explore_b.video.experiment_low_capacity import LowCapacityGate, RECIPE

    gate = LowCapacityGate(.9, torch.zeros(6), torch.ones(6))
    with torch.no_grad():
        gate.head.weight[0, 1] = 1.
    artifact = {"recipe": RECIPE, "anchor": .9, "mean": gate.mean, "std": gate.std,
                "model": gate.state_dict(), "strength": 1.}
    gates = freeze_gates({}, {"low_capacity_mean": artifact,
                              "low_capacity_tail": dict(artifact, strength=0.)}, "cpu")
    data = pair(1)
    data["previous_image_valid"][:] = False
    forward, backward = prepare(data, gates["low_capacity_mean"], backward=True)
    assert torch.all(forward.current_depth > data["current_depth"] * .9)
    torch.testing.assert_close(backward.current_depth, data["previous_depth"] * .9)
    torch.testing.assert_close(prepare(data, gates["low_capacity_tail"])[0].current_depth,
                               data["current_depth"] * .9)
    assert all(not p.requires_grad for model in gates.values() for p in model.parameters())


def test_gate_fitting_fusion_resume_and_heldout_scoring(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    device = torch.device("cpu")
    args = SimpleNamespace(lr=.0003, device=device, seed=2026, epochs=1, microbatch=1,
                           grad_accum=2, steps=2, save_every=1, validate_every=1,
                           prefetch=2, resume=False)
    scale = {"candidate_bank": [1., .9, 1.1],
             "scales": {"median": .9, "log_bias": .95, "weighted_median": .92}}
    components = SimpleNamespace(gate_frame=lambda value: frame(2, value))
    fit_gates([1.8, 2.2], [2.2], components, scale, args, {"stage": "gate"}, tmp_path)
    frozen = load(tmp_path / "gates_frozen.pt")
    assert set(frozen["models"]) == set(GATES)
    gates = freeze_gates(scale, frozen["models"], device)
    group = FusionGroup(calibration_bank(scale, gates), device, .0003)

    data = pair(1)
    rows = [{"id": f"r{i}", "sequence": "recording", "camera": "rgb", "group": "scene",
             "previous_id": str(i), "current_id": str(i + 1)} for i in range(3)]


    class Supply:
        used = {}
        allocated = {}
        ratios = {"cache": 1.}
        wait_times = []
        args = SimpleNamespace(prefetch=2, microbatch=1)

        choose = lambda self, job, evaluation: "cache"
        execute = lambda self, route, job, evaluation: (data, {}, route)
        validation = lambda self, batches: (data for _ in batches)
        abort = lambda self: None

        def suspend_prefetch(self):
            from contextlib import nullcontext
            return nullcontext()

    supply = Supply()
    identity = {"stage": "fusion"}
    from explore_b.video import experiment_train
    save = experiment_train.save

    def fail_after_first(path, state):
        if path.name == "fusion_state.pt" and state["step"] == 2:
            raise KeyboardInterrupt
        save(path, state)

    with monkeypatch.context() as restricted:
        restricted.setattr(experiment_train, "save", fail_after_first)
        import pytest
        with pytest.raises(KeyboardInterrupt):
            train_fusion({"train": rows, "dev": rows}, group, supply, args, identity, tmp_path)
    args.resume = True
    restored = FusionGroup(calibration_bank(scale, gates), device, .0003)
    train_fusion({"train": rows, "dev": rows}, restored, supply, args, identity, tmp_path)
    final = load(tmp_path / "fusion_frozen.pt")
    assert len(final["models"]) == 12
    train_epoch = json.loads((tmp_path / "fusion_train_epochs/001.json").read_text())
    assert train_epoch["valid_frames"] == len(rows)
    assert set(train_epoch["metrics"]["raw/unet_guided"]) == {"abs_rel", "rmse", "d1"}
    assert set(final["selection"]["raw/unet_guided"]["dev_metrics"]) == {"abs_rel", "rmse", "d1"}
    scorer = Scorer(scale, frozen["models"], final["models"], device)
    batches = list(score_batches(rows, 3))
    assert batches[0][1] == [-1, 0]
    assert batches[1][0][1]["id"] == rows[1]["id"]
    payload = []
    for context, prev in batches:
        scores = scorer.score(pair(len(context)), prev)
        assert len(scores) == 19
        for index, row in enumerate(context[:len(prev)]):
            payload.append({"id": row["id"], "group": row["group"],
                            "scores": {name: values[index] for name, values in scores.items()}})
    metrics = report(payload, 20)
    assert metrics["raw"]["total_pairs"] == 3
    assert 0 < metrics["raw"]["temporal_coverage_of_current_gt"] < 1
    assert metrics["raw"]["worse_rate"] == 0



def test_fusion_sampler_covers_each_epoch_and_resumes_at_short_batch():
    from explore_b.video.experiment_train import sample_steps

    rows = [{"id": (sequence, i), "sequence": sequence}
            for sequence, count in zip("abcde", (7, 6, 5, 4, 3)) for i in range(count)]
    # 25 pairs at effective batch 8, with four two-pair microbatches per full update. The short fourth update has just one pair.
    actual = list(sample_steps(rows, 71, 0, 8, 8, 2))
    assert len(actual) == 26
    for offset in (0, 13):
        epoch = actual[offset:offset + 13]
        assert sorted(pair["id"] for batch in epoch for pair in batch) == sorted(r["id"] for r in rows)
        assert [len(batch) for batch in epoch] == [2] * 12 + [1]
        first_update = [item for batch in epoch[:4] for item in batch]
        assert len({item["sequence"] for item in first_update}) >= 4
    assert actual[:13] != actual[13:]
    assert list(sample_steps(rows, 71, 3, 8, 8, 2)) == actual[12:]
    assert list(sample_steps(rows, 71, 4, 8, 8, 2)) == actual[13:]

def test_route_optimization_respects_cache_hit_limit():
    observations = {
        "cache": {"seconds": .2, "host_cpu_seconds": .1, "disk_bytes": 1000.},
        "local": {"seconds": 1., "host_cpu_seconds": .2, "disk_bytes": 0., "gpu_seconds": .6},
        "dgx": {"seconds": .5, "host_cpu_seconds": .05, "disk_bytes": 0., "gpu_seconds": .2,
                "transfer_seconds": .1},
    }
    ratios, predicted = train_ratios(observations, .05, .4)
    assert ratios["cache"] <= .4 + 1e-10
    assert np.isclose(sum(ratios.values()), 1.)
    assert predicted > 0


def test_residual_starts_at_anchor_and_can_learn_both_directions():
    from explore_b.video.experiment_residual import ScaleResidual, dev_groups

    torch.set_num_threads(2)
    model = ScaleResidual([1., .9, 1.035])
    batch = {key: value.unsqueeze(0) for key, value in frame(2., 1.9).items()}
    assert torch.equal(model(batch["rgb"], batch["depth"])[0], model.anchor.reshape(1, 1, 1, 1))
    loss = model.loss(batch)
    loss.backward()
    assert model.head.bias.grad.item() < 0
    lower_target = {key: value.unsqueeze(0) for key, value in frame(2., 1.6).items()}
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.head.bias.fill_(-.3)
    assert model(lower_target["rgb"], lower_target["depth"])[0].item() < .9
    model.loss(lower_target).backward()
    assert model.head.bias.grad.item() > 0
    with torch.no_grad():
        model.head.bias.fill_(100.)
        assert model(batch["rgb"], batch["depth"])[0].item() == pytest.approx(1.035)
        model.head.bias.fill_(-100.)
        assert model(batch["rgb"], batch["depth"])[0].item() == pytest.approx(.9 ** 2 / 1.035)
    items = [({"group": group}, False) for group in "abcdeabcde"]
    partitions, roles = dev_groups(items)
    assert sum(map(len, partitions.values())) == len(items)
    assert all(roles[item[0]["group"]] == role for role, group in partitions.items() for item in group)


def test_residual_optimizer_reduces_lr_on_plateau_and_stops(tmp_path):
    from depth_project.io import read_json

    class FlatValidationModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.value = torch.nn.Parameter(torch.tensor(2.))

        def forward(self, rgb, depth):
            return (torch.ones_like(depth),)

        def loss(self, batch):
            return self.value.square()

    args = SimpleNamespace(lr=.0001, device=torch.device("cpu"), seed=2026, epochs=8,
                           microbatch=1, resume=False)
    components = SimpleNamespace(gate_frame=lambda value: frame(2, value))
    optimization = {"weight_decay": .01, "gradient_clip": 1., "factor": .5,
                    "scheduler_patience": 0, "min_delta": .0002, "min_lr": .00001,
                    "early_stop_patience": 3}
    fit_gates([2.], [2.], components, {}, args, {"stage": "residual"}, tmp_path,
              models={"residual": FlatValidationModel()}, optimization=optimization)
    state = load(tmp_path / "gates_state.pt")
    assert state["epoch"] == 4
    assert state["best"]["residual"]["epoch"] == 1
    assert state["optimizers"]["residual"]["param_groups"][0]["lr"] == pytest.approx(.0000125)
    assert state["schedulers"]["residual"]["last_epoch"] == 4
    receipt = read_json(tmp_path / "gate_epochs" / "002.json")
    assert receipt["gradient_clip_fraction"]["residual"] == 1.
    assert receipt["next_lr"]["residual"] == pytest.approx(.00005)


def test_statistical_gate_masks_curve_and_tail():
    from explore_b.video.experiment_low_capacity import (
        FEATURES, GRID, LowCapacityGate, depth_features, group_weights, interpolate,
        losses_on_grid, tail_risk,
    )
    from explore_b.video.experiment_models import abs_rel

    depth = torch.tensor([[[[.5, 2., 7., 100.]]], [[[2., 3., 5., 8.]]]])
    canvas = torch.tensor([[[[True, True, True, False]]], [[[True, True, True, True]]]])
    gt = torch.tensor([[[[1., 2., 2., 0.]]], [[[2., 1., 6., 5.]]]])
    features = depth_features(depth, canvas)
    assert features[0, 1].item() == pytest.approx(np.log(2))
    assert features[0, 4:].tolist() == pytest.approx([1/3, 1/3])
    head = LowCapacityGate(.9, torch.zeros(len(FEATURES)), torch.ones(len(FEATURES)))
    torch.testing.assert_close(head(depth, canvas).flatten(), torch.full((2,), .9))
    with torch.no_grad():
        head.head.bias.fill_(-.5)
    assert torch.all(head(depth, canvas) < .9)
    with torch.no_grad():
        head.head.bias.fill_(.5)
    assert torch.all(head(depth, canvas) > .9)
    curve, valid = losses_on_grid(depth, gt, .9)
    for i in (0, 29, len(GRID) // 2, len(GRID)-1):
        exact = abs_rel(depth * (.9 * np.exp(GRID[i])), gt)
        torch.testing.assert_close(curve[:, i], exact)
        torch.testing.assert_close(interpolate(curve, torch.full((2,), GRID[i])), exact)
    assert valid.all()
    w = torch.from_numpy(group_weights(["large", "large", "small"]))
    assert w.tolist() == pytest.approx([.75, .75, 1.5])
    losses = torch.tensor([0.] * 19 + [.025])
    assert tail_risk(losses, torch.ones(20), torch.zeros(())).item() == pytest.approx(.02)


def test_statistical_gate_folds_and_shuffle_preserve_groups():
    from explore_b.video.experiment_low_capacity import folds_for, shuffle_within_groups

    groups = np.array(list("aaabbbbcccdeff"))
    folds = folds_for(groups, 2026)
    assert set(folds) == set(groups) and set(folds.values()) == {0, 1, 2}
    values = np.arange(len(groups))
    permuted = shuffle_within_groups(values, groups, 2026)
    assert not np.array_equal(values, permuted)
    for group in set(groups):
        mask = groups == group
        assert sorted(values[mask]) == sorted(permuted[mask])
