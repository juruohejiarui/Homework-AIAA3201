import numpy as np
import torch

from explore_b.static.routing_data import candidate_cost, cell_ids, crop_cells_for_head, scalar_curve
from explore_b.static.routing_eval import choose, margins
from explore_b.static.routing_train import Router, training_loss
from explore_b.static.scale_routing import calibration_error


def test_exact_scale_curve_handles_both_clipping_boundaries():
    p = np.array([.0008, .0012, .3, 1., 5., 11., 90.])
    gt = np.array([.002, .1, .2, 1., 4., 9., 7.])
    scales = np.array([.8, .936, 1., 1.13, 1.25])
    np.testing.assert_allclose(scalar_curve(p, gt, scales, 10), calibration_error(p, gt, scales, 10),
                               rtol=0., atol=1e-13)


def test_full_candidate_labels_and_sparse_cell_inclusion():
    w = 100
    y = np.full(63, 43)
    x = np.r_[np.full(31, 8), np.full(32, 32)]
    locations = cell_ids(y * w + x, (100, w), "kitti")
    p, gt = np.ones(63), np.full(63, 1.1)
    bank = [1., .95, .92, 1.1]
    loss, regions, mask = candidate_cost(p, gt, bank, 80., locations)
    np.testing.assert_array_equal(mask.nonzero()[0], [1])
    np.testing.assert_allclose(regions[1], loss)
    assert loss.argmin() == 3


def test_cost_regression_supervises_upward_even_when_rejected():
    gate = Router("risk_multi", [1., .95, .92, 1.1])
    x = torch.randn(2, 5, 16, 32)
    scales, scores = gate(x)
    assert (scales == 1).all()
    target = torch.tensor([[0, 1., 2., -3.], [0, 1., 2., -3.]])
    loss = training_loss(gate, (scales, scores), None, None, (target, None, None, None),
                         None, 10, {})
    loss.backward()
    assert gate.gate.head.bias.grad[-1] > 0


def test_margin_defaults_to_validation_best_member():
    predicted = np.array([[0., -.002], [0., -.003]])
    indices = np.array([0, 2])
    actual = np.array([[.1, .2, .01, .1], [.3, .2, .31, .1]])
    policy, scans = margins({"bi": (predicted, indices)}, actual, [0, .004])
    assert policy["bi"] == {"default": 2, "margin": 0}
    assert len(scans["bi"]) == 2
    np.testing.assert_array_equal(choose(predicted, indices, 0, .004), [0, 0])
    xy = crop_cells_for_head([(480, 640)], "nyu", torch.device("cpu"))
    assert xy.shape == (1, 4, 4, 2)
