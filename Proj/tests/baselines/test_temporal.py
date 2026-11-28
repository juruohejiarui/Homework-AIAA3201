"""Analytic fixtures catch warp direction, out-of-bounds and trajectory errors."""
import numpy as np

from depth_project.baselines.temporal import consistent, grid, inside, sample


def test_forward_gather_direction_and_translation():
    h, w = 12, 18
    g = grid((h, w))
    f = np.zeros((h, w, 2), np.float32)
    f[..., 0] = 2
    b = -f
    mask = consistent(f, b, .01, .5)
    assert np.array_equal(mask, g[..., 0] <= w-3)
    d0 = g[..., 0]
    d1 = d0-2  # identical content translated right by two pixels
    assert np.all(sample(d1, g+f)[mask] == d0[mask])
    assert np.mean(np.abs(sample(d1, g-f)[mask]-d0[mask])) > 0


def test_fb_rejection_and_out_of_bounds():
    f = np.zeros((8, 9, 2), np.float32)
    b = np.zeros_like(f)
    b[3, 4] = [3, 0]
    mask = consistent(f, b, .01, .5)
    assert not mask[3, 4]
    assert mask.sum() == 71
    q = grid((8, 9))
    q[..., 0] += 9
    assert not inside(q, (8, 9)).any()


def test_centered_second_difference_linear_trajectory():
    g = grid((12, 18))
    f = np.zeros_like(g); f[..., 0] = 1
    d = g[..., 0]
    # translating spatial content plus linear true depth change yields zero curvature
    before, center, after = d+1-.2, d, d-1+.2
    residual = sample(before, g-f)-2*center+sample(after, g+f)
    assert np.max(np.abs(residual[:, 1:-1])) < 2e-6
