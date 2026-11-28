import numpy as np
import torch

from explore_b.static.adaptive_eval import summarize
from explore_b.static.adaptive_models import VARIANTS, ScaleGate, fit_direct, point_scale, resize
from explore_b.static.adaptive_train import Example, train_joint


def test_direct_absrel_weighting_and_positive_bank():
    pairs = [(np.array([1., 2.]), np.array([1., 1.])),
             (np.array([.5]), np.array([1.]))]
    fit = fit_direct(pairs)
    assert fit["direct"]["weighted_median"] == .5
    assert fit["bank"][0] == 1.
    assert fit["bank"][2] == 1.25
    assert fit["up_count"] == 1


def test_identity_bounds_and_native_sampling():
    x = torch.randn(2, 5, 16, 32)
    for variant in VARIANTS:
        gate = ScaleGate(variant, [1., .8, 1.2])
        scale, _ = gate(x)
        assert torch.isfinite(scale).all()
        assert (scale - 1).abs().max() < .01
        assert scale.min() >= .8 and scale.max() <= 1.2
    field = torch.rand(2, 1, 4, 8)
    h, w = 30, 42
    y = (torch.arange(h) + .5) * 2 / h - 1
    x = (torch.arange(w) + .5) * 2 / w - 1
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    xy = torch.stack([xx, yy], dim=-1).reshape(1, -1, 2).expand(2, -1, -1)
    torch.testing.assert_close(point_scale(field, xy), resize(field, (h, w)).reshape(2, -1),
                               atol=1e-6, rtol=1e-6)


def test_joint_epoch_resume_preserves_individual_checkpoints(tmp_path):
    cfg = {"seeds": [2026], "epochs": 1, "learning_rate": 3e-4, "batch_size": 2}
    sample = Example(torch.rand(5, 16, 32), torch.tensor([2., 1., 2.]),
                     torch.tensor([1.9, 1., 1.9]), torch.tensor([0, 7, 33]), (16, 32))
    rows = [sample, sample]
    args = (tmp_path, rows, rows, [1., .8, 1.2], 10, torch.device("cpu"))
    models, best, history = train_joint(cfg, *args)
    resumed, best_again, history_again = train_joint(cfg, *args)
    assert set(models) == {f"{name}_2026" for name in VARIANTS}
    assert best == best_again and history == history_again
    for name in models:
        torch.testing.assert_close(models[name](sample.x[None])[0], resumed[name](sample.x[None])[0])


def test_paired_tail_audit_and_bookstore_subgroup():
    def row(i, group, loss):
        return dict(id=str(i), group=group, abs_rel=loss, rmse=1., d1=.9, scale=1.,
                    sq_rel=.1, rmse_log=.1, d2=.95, d3=.99)
    raw = [row(1, "bookstore_0001", .10), row(2, "any", .10)]
    direct = [row(1, "bookstore_0001", .12), row(2, "any", .09)]
    gate = [row(1, "bookstore_0001", .10), row(2, "any", .11)]
    results, audit = summarize({"raw": raw, "direct": direct, "gate": gate}, "direct", 20)
    assert results["raw"]["worse_count"] == 0
    assert results["gate"]["worse_005"] == .5
    assert results["gate"]["bookstore"]["worse_count"] == 0
    assert results["gate"]["without_bookstore"]["worse_count"] == 1
    assert audit["gate"]["rescued"] == ["1"] and audit["gate"]["introduced"] == ["2"]
