"""Reproducible NYU global calibration: prepare, predict, select, freeze, test."""
import argparse
import json
import re
from pathlib import Path

import h5py
import numpy as np

from depth_project.course.common import NYU_PROTOCOL, nyu_score
from depth_project.data.nyuv2 import load_standard_splits
from depth_project.io import file_hash, write_json
from depth_project.paths import PROJECT

METHODS = ('median', 'log_bias', 'relative_l2')
KEYS = ('abs_rel', 'rmse_m', 'delta1')


def scene_split(ids, scenes, seed, fraction):
    groups = sorted({scenes[i] for i in ids})
    if len(groups) < 2 or not 0 < fraction < 1:
        raise ValueError('Need at least two scenes and a validation fraction in (0,1)')
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    held = set(groups[:min(len(groups)-1, max(1, round(len(groups)*fraction)))])
    return ([i for i in ids if scenes[i] not in held],
            [i for i in ids if scenes[i] in held])


def pairs(ids, predictions, source):
    for i in ids:
        p = np.load(predictions / f'{i:04d}.npy').astype(np.float64)
        t = source['depths'][i-1].T.astype(np.float64)
        if p.shape != (480, 640) or not np.isfinite(p).all() or np.any(p <= 0):
            raise ValueError(f'Invalid positive raw metric prediction: {i}')
        yield i, p, t


def fit(ids, predictions, source):
    medians, logs, numerator, denominator = [], [], [], []
    for _, p, t in pairs(ids, predictions, source):
        p, t = p[45:471, 41:601], t[45:471, 41:601]
        valid = np.isfinite(t) & (t > .001) & (t < 10)
        if not valid.any():
            raise ValueError('Empty fitting mask')
        ratio = t[valid] / p[valid]
        medians.append(float(np.median(ratio)))
        logs.append(float(np.log(ratio).mean()))
        relative = 1 / ratio
        numerator.append(float(relative.mean()))
        denominator.append(float(np.square(relative).mean()))
    result = dict(median=float(np.median(medians)), log_bias=float(np.exp(np.mean(logs))),
                  relative_l2=float(np.sum(numerator)/np.sum(denominator)))
    if not all(np.isfinite(s) and s > 0 for s in result.values()):
        raise ValueError('Invalid fitted scale')
    return result


def score(ids, predictions, source, scales):
    rows = {name: [] for name in scales}
    for i, p, t in pairs(ids, predictions, source):
        for name, scale in scales.items():
            rows[name].append({'image_id': i, **nyu_score(p * scale, t)})
    return {name: {k: float(np.mean([r[k] for r in items])) for k in KEYS}
            for name, items in rows.items()}, rows


def pinned(path, value):
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError(f'Provenance changed; use a new output directory: {path}')
    write_json(path, value)


def predict_missing(ids, folder, source, weights, label):
    folder.mkdir(exist_ok=True)
    missing = [i for i in ids if not (folder / f'{i:04d}.npy').exists()]
    if not missing:
        return
    from depth_project.models.unidepth import UniDepthAdapter

    model = UniDepthAdapter(weights, fp32=True)
    for n, i in enumerate(missing, 1):
        rgb = source['images'][i - 1].transpose(2, 1, 0).astype(np.uint8)
        prediction = model.predict(rgb)
        temporary = folder / f'{i:04d}.part.npy'
        np.save(temporary, prediction)
        temporary.replace(folder / f'{i:04d}.npy')
        if n % 100 == 0 or n == len(missing):
            print(f'{label} predictions {n}/{len(missing)}', flush=True)


def run(config_path, stage):
    cfg = json.loads(config_path.read_text())
    def location(key):
        p = Path(cfg[key])
        return p if p.is_absolute() else PROJECT / p
    root = location('output')
    root.mkdir(parents=True, exist_ok=True)
    mat, split, weights = (location(k) for k in ('mat', 'split', 'weights'))
    development_predictions = root / 'development_predictions'
    development_predictions.mkdir(exist_ok=True)
    ids = {k: v.tolist() for k, v in load_standard_splits(split).items()}
    record = {'config': cfg, 'protocol': NYU_PROTOCOL,
              'files': {str(p): file_hash(p) for p in
                        (mat, split, weights/'config.json', weights/'model.safetensors', Path(__file__),
                         PROJECT/'src/depth_project/models/unidepth.py')},
              'inference': {'model': 'unidepthv2-vits14', 'fp32': True,
                            'resolution_level': 9, 'input': 'RGB only', 'raw_cache': 'unclipped metres'}}
    pinned(root/'identity.json', record)
    with h5py.File(mat) as source:
        scenes = {}
        for i in ids['development'] + ids['test']:
            scene = ''.join(chr(int(v)) for v in source[source['scenes'][0, i-1]][:].ravel())
            scenes[i] = re.sub(r'(?<=\d)[a-z]$', '', scene)
        if {scenes[i] for i in ids['development']} & {scenes[i] for i in ids['test']}:
            raise ValueError('Physical scenes overlap official development and test')
        fitting, validation = scene_split(ids['development'], scenes, cfg['seed'], cfg['validation_fraction'])
        protocol = {'fit_ids': fitting, 'validation_ids': validation, 'test_ids': ids['test'],
                    'scenes': scenes, 'seed': cfg['seed'], 'selection_metric': 'validation image-mean AbsRel',
                    'candidates': list(METHODS), 'final_fit': 'all 795 official development images'}
        # JSON roundtrip normalizes integer object keys.
        pinned(root/'protocol.json', json.loads(json.dumps(protocol)))
        if stage == 'prepare':
            print(f'Prepared: fit={len(fitting)}, validation={len(validation)}, test={len(ids["test"])}', flush=True)
            return
        if stage in ('predict', 'run'):
            predict_missing(ids['development'], development_predictions, source, weights, 'Development')
            if stage == 'predict':
                return
        if stage in ('select', 'run'):
            candidates = fit(fitting, development_predictions, source)
            validation_scores, rows = score(validation, development_predictions, source,
                                             {'raw': 1., **candidates})
            selected = min(METHODS, key=lambda name: validation_scores[name]['abs_rel'])
            # Freeze method BEFORE full-development refit and BEFORE accessing test predictions/GT.
            selection = {'method': selected, 'fit_scales': candidates, 'validation': validation_scores,
                         'selection_metric': 'abs_rel', 'fit_count': len(fitting),
                         'validation_count': len(validation), 'protocol_sha256': file_hash(root/'protocol.json')}
            pinned(root/'selection.json', selection)
            write_json(root/'validation_per_image.json', rows)
            final_scales = fit(ids['development'], development_predictions, source)
            frozen = {'method': selected, 'scale': final_scales[selected],
                      'legacy_scale': final_scales['median'], 'development_count': 795,
                      'selection_sha256': file_hash(root/'selection.json'),
                      'identity_sha256': file_hash(root/'identity.json'),
                      'prediction_hashes': {f'{i:04d}.npy': file_hash(development_predictions/f'{i:04d}.npy')
                                            for i in ids['development']}}
            pinned(root/'frozen_scale.json', frozen)
            print('Selected', selected, 'scale', frozen['scale'], flush=True)
            if stage == 'select':
                return
        if stage in ('test', 'run'):
            frozen = json.loads((root/'frozen_scale.json').read_text())
            if (frozen['identity_sha256'] != file_hash(root/'identity.json') or
                    frozen['selection_sha256'] != file_hash(root/'selection.json')):
                raise ValueError('Frozen calibration provenance changed')
            # The method and scale are frozen before any held-out prediction or scoring.
            test_predictions = root / 'test_predictions'
            predict_missing(ids['test'], test_predictions, source, weights, 'Test')
            metrics, rows = score(ids['test'], test_predictions, source,
                                  {'raw': 1., 'legacy': frozen['legacy_scale'], 'selected': frozen['scale']})
            write_json(root/'test_per_image.json', rows)
            result = {'count': 654, 'scale': frozen['scale'], 'method': frozen['method'],
                      'frozen_sha256': file_hash(root/'frozen_scale.json'), 'metrics': metrics,
                      'test_prediction_hashes': {f'{i:04d}.npy': file_hash(test_predictions/f'{i:04d}.npy')
                                                 for i in ids['test']}}
            write_json(root/'test.json', result)
            print(json.dumps({k:v for k,v in result.items() if k != 'test_prediction_hashes'}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=PROJECT/'configs/explore_b/nyu_mat.json')
    parser.add_argument('--stage', choices=('prepare', 'predict', 'select', 'test', 'run'), default='run')
    args = parser.parse_args()
    run(args.config, args.stage)


if __name__ == '__main__':
    main()
