import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from explore_b.static import calibration_store as suite
from explore_b.static.calibration_scene_audit import select_samples


def test_transitions_exhaustive_with_raw_fallback_and_tiny_regression():
    raw = np.ones(6)
    fixed = np.array([1.2, .8, .8, 1.2, .8, 1.2])
    calibrated = np.array([1., 1.1, .7, 1.1, 1.+1e-12, 1.-1e-12])
    assert suite.transition(raw, fixed, calibrated).tolist() == [
        'rescued', 'introduced', 'kept_improved', 'kept_harmed', 'introduced', 'rescued']


def test_sampling_covers_rare_harm_and_other_physical_scene():
    states = np.array(['introduced', 'kept_harmed', 'kept_harmed', 'kept_harmed'])
    info = [{'group': x} for x in ['a', 'a', 'a', 'b']]
    picked = select_samples(states, np.array([.4, .9, .5, .6]), np.zeros(4), info)
    assert (0, 'introduced', 'largest_abs_delta_fixed') in picked
    kept = [x[0] for x in picked if x[1] == 'kept_harmed']
    assert kept == [1, 3]


def test_canonical_results_keep_metrics_and_reject_changed_cohort(tmp_path, monkeypatch):
    monkeypatch.setattr(suite, 'PROJECT', tmp_path)
    monkeypatch.setattr(suite, 'dataset_spec', lambda *args:
                        ({}, {'test': [SimpleNamespace(id='1', group='scene'), SimpleNamespace(id='2', group='scene')]}))
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    cfg = {'output': 'merged', 'learning_rate': .0003,
           'comparison': {'raw': 'router/raw', 'reference': 'router/fixed_best'}}
    for ds in ('nyu', 'kitti'):
        root = tmp_path/'merged'/ds
        root.mkdir(parents=True)
        suite.freeze(cfg, root, {})
        rows = [{'id': str(i), 'group': 'scene', 'abs_rel': .1*i, 'rmse': .2, 'd1': .9, 'scale': 1.}
                for i in (1, 2)]
        metrics = {f'router/{k}': {'abs_rel': .15, 'rmse': .2, 'd1': .9,
                   'bootstrap_vs_direct': {'abs_rel_delta': [-.01,.02]}} for k in ('raw', 'fixed_best')}
        write(root/'test.json', {'frozen_sha256': suite.file_hash(root/'frozen.json'), 'metrics': metrics})
        write(root/'test_per_image.json', {'router/raw': rows, 'router/fixed_best': rows})
    result = suite.refresh(cfg)
    assert set(result) == {'nyu', 'kitti'}
    assert result['kitti']['matrix']['router/raw']['equal_count'] == 2
    assert result['nyu']['matrix']['router/raw']['bootstrap_vs_direct']['abs_rel_delta']==[-.01,.02]
    with pytest.raises(ValueError, match='configuration changed'):
        suite.verify({**cfg,'learning_rate':.001},tmp_path/'merged/nyu')
    target = tmp_path/'merged/kitti/test_per_image.json'
    value = json.loads(target.read_text())
    value['router/fixed_best'].reverse()
    write(target, value)
    with pytest.raises(ValueError, match='Different cohort'):
        suite.refresh(cfg)


def test_native_map_merge_preserves_both_model_families(tmp_path):
    root=tmp_path/'nyu'
    root.mkdir()
    a,b=tmp_path/'a',tmp_path/'b'
    a.mkdir();b.mkdir()
    np.savez(a/'1.npz',native_shape=[480,640],unet_gate_42=np.ones((2,3)))
    np.savez(b/'1.npz',native_hw=[480,640],unet_soft_42=np.full((2,3),.95))
    suite.merge_maps(root,'adaptive',a)
    suite.merge_maps(root,'router',b)
    with np.load(root/'scale_maps/1.npz',allow_pickle=False) as z:
        assert set(z.files)=={'native_hw','adaptive/unet_gate_42','router/unet_soft_42'}
        np.testing.assert_array_equal(z['adaptive/unet_gate_42'],np.ones((2,3)))
    np.savez(b/'1.npz',native_hw=[375,1242],unet_soft_42=np.full((2,3),.95))
    with pytest.raises(ValueError,match='native map shape'):
        suite.merge_maps(root,'router',b)


def test_existing_eval_uses_frozen_results_without_gpu(tmp_path,monkeypatch):
    from explore_b.static import calibration
    cfg={'output':'unused'}
    suite.freeze(cfg,tmp_path,{})
    (tmp_path/'test.json').write_text(json.dumps({'frozen_sha256':suite.file_hash(tmp_path/'frozen.json')}))
    monkeypatch.setattr(calibration,'load_models',lambda *a:pytest.fail('Unexpected model execution'))
    calibration.evaluate(cfg,tmp_path,{},recompute=False)
