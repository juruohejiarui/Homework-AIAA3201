import numpy as np

from explore_b.static.calibration_ensemble import registry, score


def test_ensemble_averages_before_clipping_and_scoring():
    pred = np.array([8., 2.])
    gt = np.array([10., 2.])
    members = [np.array([.5, 1.]), np.array([2., 1.])]
    # The first member depths are 4 and 16. Clipping either member first changes the mean.
    assert score(pred, gt, members, 10)["abs_rel"] == 0.


def test_ensemble_registry_keeps_seeds_and_validation_policies_separate():
    family = ["risk_multi_2026", "risk_multi_42", "risk_multi_114"]
    frozen = {"phases": {"router": {"checkpoint_sha256": dict.fromkeys(family, "digest")}}}
    rows = {f"router/{name}{suffix}": [] for name in family for suffix in ("", "_margin")}
    rows["router/latent_multi"] = []
    models = registry(frozen, [2026, 42, 114], rows)
    assert set(models) == {"router/risk_multi_ensemble", "router/risk_multi_margin_ensemble"}
    assert models["router/risk_multi_margin_ensemble"]["members"] == [
        f"router/{name}_margin" for name in family]
