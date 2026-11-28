"""Canonical calibration state, results and integrity checks; no legacy source folders."""
import hashlib
import json
from pathlib import Path

import numpy as np

from depth_project.io import file_hash, read_json, write_json
from depth_project.paths import PROJECT
from explore_b.static.adaptive_data import dataset_spec

CONFIG = PROJECT/'configs/explore_b/scale_calibration.json'
STATES = ('rescued', 'introduced', 'kept_improved', 'kept_harmed')


def signature(cfg):
    ignored = {'output', 'comparison', 'sample_methods', 'sample_per_transition',
               'development_sample_images_per_split', 'notes', 'scene_labels', 'scene_label_provenance'}
    return hashlib.sha256(json.dumps({k:v for k,v in cfg.items() if k not in ignored},
                                    sort_keys=True).encode()).hexdigest()


def transition(raw, reference, calibrated):
    before, after = np.asarray(reference) > raw, np.asarray(calibrated) > raw
    return np.select([before & ~after, ~before & after, ~before & ~after],
                     ['rescued', 'introduced', 'kept_improved'], default='kept_harmed')


def freeze(cfg, root, phases):
    write_json(root/'frozen.json', {'schema': 'calibration-frozen-v1', 'config_signature': signature(cfg),
        'phases': phases, 'cache_receipts': {s:file_hash(root/'cache'/s/'identity.json')
                                          for s in ('train','dev','test') if (root/'cache'/s/'identity.json').exists()}})
    if (root/'validation.json').exists():
        val=read_json(root/'validation.json')
        val['frozen_sha256']=file_hash(root/'frozen.json')
        write_json(root/'validation.json',val)


def verify(cfg, root, checkpoints=True):
    frozen = read_json(root/'frozen.json')
    if frozen['schema'] != 'calibration-frozen-v1' or frozen['config_signature'] != signature(cfg):
        raise ValueError('Frozen calibration configuration changed')
    for split, digest in frozen['cache_receipts'].items():
        if digest != file_hash(root/'cache'/split/'identity.json'):
            raise ValueError(f'Changed {split} cache receipt')
    if checkpoints:
        for phase, state in frozen['phases'].items():
            for name, digest in state.get('checkpoint_sha256', {}).items():
                if file_hash(root/'models'/phase/'checkpoints'/f'{name}.pt') != digest:
                    raise ValueError(f'Changed checkpoint {phase}/{name}')
    return frozen


def save_evaluation(root, phase, split, rows, metrics, actions=None):
    path = root/f'{split}_per_image.json'
    existing = read_json(path) if path.exists() else {}
    existing.update({f'{phase}/{k}':v for k,v in rows.items()})
    write_json(path, existing)
    path = root/('validation.json' if split=='dev' else 'test.json')
    summary = read_json(path) if path.exists() else {'metrics': {}}
    summary['metrics'].update({f'{phase}/{k}':v for k,v in metrics.items()})
    summary.update(count=len(next(iter(rows.values()))))
    if (root/'frozen.json').exists():
        summary['frozen_sha256']=file_hash(root/'frozen.json')
    write_json(path, summary)
    if actions:
        path = root/f'{split}_actions.json'
        existing = read_json(path) if path.exists() else {'ids':[r['id'] for r in actions], 'actions':{}}
        if existing['ids'] != [r['id'] for r in actions]:
            raise ValueError('Action IDs changed')
        existing['actions'].update({f'{phase}/{k}':[r['actions'][k] for r in actions]
                                   for k in actions[0]['actions']})
        write_json(path, existing)


def merge_maps(root, phase, folder):
    target = root/'scale_maps'
    target.mkdir(exist_ok=True)
    for src in Path(folder).glob('*.npz'):
        dst = target/src.name
        prior = {}
        if dst.exists():
            with np.load(dst, allow_pickle=False) as z:
                prior = {k:z[k] for k in z.files}
        with np.load(src, allow_pickle=False) as z:
            for key in z.files:
                name = 'native_hw' if key in ('native_hw','native_shape') else f'{phase}/{key}'
                if name == 'native_hw' and name in prior and not np.array_equal(prior[name],z[key]):
                    raise ValueError('Incompatible native map shape')
                prior[name] = z[key]
        temporary = dst.with_suffix('.part')
        with temporary.open('wb') as stream:
            np.savez(stream, **prior)
        temporary.replace(dst)


def refresh(cfg, datasets=('nyu','kitti')):
    merged = {}
    for ds in datasets:
        root = PROJECT/cfg['output']/ds
        verify(cfg, root)
        _, cohorts = dataset_spec(cfg, ds)
        expected = [r.id for r in cohorts['test']]
        data = read_json(root/'test_per_image.json')
        result = read_json(root/'test.json')
        if result.get('frozen_sha256') != file_hash(root/'frozen.json'):
            raise ValueError(f'Results belong to another frozen state: {ds}')
        raw = np.array([r['abs_rel'] for r in data[cfg['comparison']['raw']]])
        fixed = np.array([r['abs_rel'] for r in data[cfg['comparison']['reference']]])
        transitions = {}
        for name, rows in data.items():
            if [r['id'] for r in rows] != expected or len(set(expected)) != len(expected):
                raise ValueError(f'Different cohort: {ds}/{name}')
            loss = np.array([r['abs_rel'] for r in rows])
            states = transition(raw, fixed, loss)
            counts = {s:int((states==s).sum()) for s in STATES}
            old = result['metrics'].get(name,{})
            for metric in ('abs_rel','rmse','d1'):
                mean = float(np.mean([r[metric] for r in rows]))
                if metric in old and not np.isclose(old[metric],mean,rtol=0,atol=1e-12):
                    raise ValueError(f'Metric mismatch {ds}/{name}/{metric}')
                old[metric] = mean
            old.update(count=len(rows), transitions=counts, harm_count=int((loss>raw).sum()),
                improved_count=int((loss<raw).sum()), equal_count=int((loss==raw).sum()),
                mean_delta_raw=float((loss-raw).mean()), mean_delta_fixed=float((loss-fixed).mean()))
            result['metrics'][name] = old
            transitions[name] = {s:[x for x,t in zip(expected,states) if t==s] for s in STATES}
        result.update(schema='calibration-results-v1',dataset=ds,count=len(expected),comparison=cfg['comparison'],
                      frozen_sha256=file_hash(root/'frozen.json'))
        write_json(root/'test.json',result)
        write_json(root/'transitions.json',transitions)
        write_json(root/'cohort.json',{'dataset':ds,'splits':{s:[{'id':r.id,'group':r.group} for r in rr]
                                                          for s,rr in cohorts.items()}})
        merged[ds]={'matrix':result['metrics'],'per_image':data,'transitions':transitions,
                    'rows':cohorts['test'],'cohorts':cohorts}
        print(f'{ds}: {len(expected)} test IDs, {len(data)} settings verified',flush=True)
    return merged
