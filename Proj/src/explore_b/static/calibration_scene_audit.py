"""Deterministic transition, scene and measured-depth audit of the complete matrix."""
from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import re

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw

from depth_project.io import read_json, write_json
from depth_project.paths import PROJECT
from explore_b.static.adaptive_data import load_frame
from explore_b.static.calibration_store import transition

STATES = ('rescued', 'introduced', 'kept_improved', 'kept_harmed')


def csv_file(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def overview(loss, baseline, reference, info, indices):
    selected = np.asarray(indices)
    delta = loss[selected]-baseline[selected]
    state = transition(baseline[selected], reference[selected], loss[selected])
    return {'n': len(selected), 'abs_rel': float(loss[selected].mean()),
            'delta_raw': float(delta.mean()), 'delta_fixed': float((loss-reference)[selected].mean()),
            'improved': int((delta < 0).sum()), 'equal': int((delta == 0).sum()),
            'harmed': int((delta > 0).sum()), 'harmed_gt005': int((delta > .005).sum()),
            **{s: int((state == s).sum()) for s in STATES},
            'median_gt_m': float(np.median([info[i]['median_gt_m'] for i in selected])),
            'median_raw_ratio': float(np.median([info[i]['raw_median_ratio'] for i in selected]))}


def select_samples(states, loss, reference, info, per_state=2):
    """Largest contrast and nearest median contrast, preferring a different physical group."""
    selected = []
    for state in STATES:
        candidates = np.flatnonzero(states == state)
        if not len(candidates):
            continue
        contrast = np.abs(loss[candidates]-reference[candidates])
        first = int(candidates[np.argmax(contrast)])
        selected.append((first, state, 'largest_abs_delta_fixed'))
        if per_state > 1 and len(candidates) > 1:
            order = candidates[np.argsort(np.abs(contrast-np.median(contrast)), kind='stable')]
            second = next((int(i) for i in order if info[i]['group'] != info[first]['group']),
                          next(int(i) for i in order if i != first))
            selected.append((second, state, 'near_median_abs_delta_fixed'))
    return selected


def paint_depth(value, valid, maximum):
    norm = np.clip(np.log1p(value)/np.log1p(maximum), 0, 1)
    out = cv2.cvtColor(cv2.applyColorMap((norm*255).astype(np.uint8), cv2.COLORMAP_TURBO),
                       cv2.COLOR_BGR2RGB)
    out[~valid] = 0
    if valid.mean() < .3:
        out = cv2.dilate(out, np.ones((3, 3), np.uint8))  # Display-only sparse markers.
    return out


def panels(images, labels, text):
    result = Image.new('RGB', (1536, 240), 'white')
    draw = ImageDraw.Draw(result)
    for k, (array, label) in enumerate(zip(images, labels)):
        draw.text((256*k+3, 4), label, fill='black')
        im = Image.fromarray(array).convert('RGB')
        im.thumbnail((252, 175))
        result.paste(im, (256*k+(256-im.width)//2, 23))
    draw.text((5, 202), text[:220], fill='black')
    return result


def run(cfg, merged):
    output = PROJECT/cfg['output']
    source_cfg = cfg
    kitti_labels = {'labels':cfg['scene_labels']['kitti']}
    metadata, aggregates, selected_records, development = {}, [], [], {}
    for ds, content in merged.items():
        data, rows = content['per_image'], content['rows']
        raw = np.array([r['abs_rel'] for r in data[cfg['comparison']['raw']]])
        fixed = np.array([r['abs_rel'] for r in data[cfg['comparison']['reference']]])
        source = PROJECT/source_cfg['output']/ds
        info = []
        for row in rows:
            with np.load(source/'cache/test'/f'{row.id}.npz', allow_pickle=False) as f:
                gt = f['gt'].astype(np.float64)
                pred = f['depth'].ravel()[f['index']].astype(np.float64)
                median, q10, q90 = np.quantile(gt, [.5, .1, .9])
                scene = re.sub(r'_\d+$', '', row.group) if ds == 'nyu' else kitti_labels['labels'][row.group]
                record = {'id': row.id, 'group': row.group, 'scene_type': scene,
                    'median_gt_m': float(median), 'mean_gt_m': float(gt.mean()),
                    'p10_gt_m': float(q10), 'p90_gt_m': float(q90), 'valid_pixels': len(gt),
                    'gt_pixel_fraction': len(gt)/f['depth'].size,
                    'raw_median_ratio': float(np.median(pred/gt)),
                    'raw_underestimate_fraction': float((pred < gt).mean()),
                    'raw_absrel': float(raw[len(info)]), 'fixed_absrel': float(fixed[len(info)])}
                info.append(record)
        q = np.quantile([r['median_gt_m'] for r in info], [.25, .5, .75])
        depth_bins = cfg['comparison']['depth_bins_m'][ds]
        bins = defaultdict(list)
        for i, r in enumerate(info):
            bins['scene_type', r['scene_type']].append(i)
            bins['physical_group', r['group']].append(i)
            bucket = min(int(np.searchsorted(depth_bins, r['median_gt_m'], side='right')-1), len(depth_bins)-2)
            bins['depth_bin', f'[{depth_bins[bucket]},{depth_bins[bucket+1]})m'].append(i)
            quartile = np.searchsorted(q, r['median_gt_m'], side='right')+1
            bins['depth_quartile', str(quartile)].append(i)
            ratio = r['raw_median_ratio']
            bias = ('under_<0.98' if ratio < .98 else 'near_0.98-1.02' if ratio <= 1.02 else
                    'over_1.02-1.10' if ratio <= 1.10 else 'over_>1.10')
            bins['raw_bias', bias].append(i)
        for method, rr in data.items():
            loss = np.array([r['abs_rel'] for r in rr])
            for (kind, value), ids in bins.items():
                aggregates.append({'dataset': ds, 'method': method, 'kind': kind, 'value': value,
                                   **overview(loss, raw, fixed, info, ids)})
            # Four-category depth and bias summaries for the full matrix, not just selected heads.
            states = transition(raw, fixed, loss)
            for state in STATES:
                ids = np.flatnonzero(states == state)
                if len(ids):
                    aggregates.append({'dataset': ds, 'method': method, 'kind': 'transition', 'value': state,
                                       **overview(loss, raw, fixed, info, ids)})
            if method in cfg['sample_methods']:
                for i, state, reason in select_samples(states, loss, fixed, info, cfg['sample_per_transition']):
                    selected_records.append({'dataset': ds, 'method': method, 'transition': state,
                       'selection': reason, **info[i], 'calibrated_absrel': float(loss[i]),
                       'delta_raw': float(loss[i]-raw[i]), 'delta_fixed': float(loss[i]-fixed[i]),
                       'scale': rr[i]['scale']})
        metadata[ds] = info
        development[ds] = []
        for split in ('train', 'dev'):
            population = content['cohorts'][split]
            rng = np.random.default_rng(cfg['comparison']['seed'])
            selected = rng.choice(len(population), min(cfg['development_sample_images_per_split'],
                                                      len(population)), replace=False)
            for pos in sorted(selected):
                row = population[pos]
                with np.load(source/'cache'/split/f'{row.id}.npz', allow_pickle=False) as f:
                    gt = f['gt'].astype(np.float64)
                    pred = f['depth'].ravel()[f['index']].astype(np.float64)
                    development[ds].append({'split': split, 'id': row.id, 'group': row.group,
                       'population_images': len(population), 'median_gt_m': float(np.median(gt)),
                       'p10_gt_m': float(np.quantile(gt, .1)), 'p90_gt_m': float(np.quantile(gt, .9)),
                       'raw_median_ratio': float(np.median(pred/gt))})
        write_json(output/ds/'image_metadata.json', info)
        write_json(output/ds/'development_sample_metadata.json', development[ds])
        print(f'{ds}: measured GT depths and scene aggregates completed', flush=True)
        render_samples(cfg, ds, source_cfg, source, rows, data, selected_records, output)
    write_json(output/'scene_aggregates.json', aggregates)
    write_json(output/'sample_cases.json', selected_records)
    csv_file(output/'scene_aggregates.csv', aggregates)
    csv_file(output/'sample_cases.csv', selected_records)
    csv_file(output/'matrix.csv', [{'dataset': ds, 'method': method,
             **{k: v for k, v in m.items() if k != 'transitions'}, **m['transitions']}
             for ds, content in merged.items() for method, m in content['matrix'].items()])
    # A compact method x depth-quarter view complements complete machine-readable tables.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, ds in zip(axes, ('nyu', 'kitti')):
        for method in cfg['sample_methods']:
            vals = sorted([r for r in aggregates if r['dataset'] == ds and r['method'] == method
                           and r['kind'] == 'depth_quartile'], key=lambda r:r['value'])
            ax.plot(range(1, 5), [-r['delta_raw'] for r in vals], marker='o', label=method.split('/')[-1])
        ax.axhline(0, color='black', lw=.7)
        ax.set(title=f'{ds}: measured-depth quartiles', xlabel='Shallow to deep quartile',
               ylabel='Mean AbsRel reduction vs raw')
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output/'depth_quartiles.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, ds in zip(axes, ('nyu', 'kitti')):
        records = metadata[ds]
        harmed = np.array([r['fixed_absrel'] > r['raw_absrel'] for r in records])
        ax.scatter([r['median_gt_m'] for r in records], [r['raw_median_ratio'] for r in records],
                   c=np.where(harmed, '#d35b40', '#287bb5'), s=12, alpha=.6)
        ax.axhline(1, c='black', lw=.7)
        ax.set(title=f'{ds}: orange=fixed harmed, blue=improved', xlabel='Per-image GT median (m)',
               ylabel='Median raw/GT ratio')
    fig.tight_layout()
    fig.savefig(output/'bias_depth_scatter.png', dpi=160)
    plt.close(fig)
    from explore_b.static.calibration_audit_report import write_report
    write_report(cfg, merged, metadata, aggregates, selected_records, development)
    print('Audit complete:', output, flush=True)


def render_samples(cfg, ds, source_cfg, source, rows, data, selected, output):
    row_map = {r.id:r for r in rows}
    index = {r.id:i for i,r in enumerate(rows)}
    cases = [r for r in selected if r['dataset'] == ds]
    limit = 10 if ds == 'nyu' else 80
    context = h5py.File(PROJECT/source_cfg['datasets'][ds]['mat']) if ds == 'nyu' else None
    rendered = defaultdict(list)
    try:
        for case in cases:
            sample_id, method = case['id'], case['method']
            with np.load(source/'cache/test'/f'{sample_id}.npz', allow_pickle=False) as f:
                pred, idx, gt = f['depth'].astype(np.float64), f['index'], f['gt'].astype(np.float64)
            rgb, _, _ = load_frame(row_map[sample_id], ds, context)
            valid = np.zeros(pred.shape, bool)
            valid.ravel()[idx] = True
            truth = np.zeros(pred.shape)
            truth.ravel()[idx] = gt
            reference_scale = data[cfg['comparison']['reference']][index[sample_id]]['scale']
            name = method.split('/', 1)[1]
            if name.startswith('unet'):
                map_root = source/'scale_maps'
                with np.load(map_root/f'{sample_id}.npz', allow_pickle=False) as f:
                    field = cv2.resize(f[method], (pred.shape[1], pred.shape[0]), interpolation=cv2.INTER_LINEAR)
            else:
                field = case['scale']
            raw = np.clip(pred, .001, limit)
            fixed = np.clip(pred*reference_scale, .001, limit)
            calibrated = np.clip(pred*field, .001, limit)
            measured = float(np.mean(np.abs(calibrated.ravel()[idx]-gt)/gt))
            if not np.isclose(measured, case['calibrated_absrel'], rtol=0, atol=1e-7):
                raise ValueError(f'Visualization does not reproduce scored prediction: {ds}/{method}/{sample_id}')
            delta = np.zeros_like(pred)
            delta[valid] = (np.abs(calibrated[valid]-gt)-np.abs(raw[valid]-gt))/gt
            # BGR->RGB: blue improves, red worsens, white is zero; +/- .05 absolute AbsRel.
            a = np.clip(delta/.05, -1, 1)
            diff = np.ones((*pred.shape, 3), np.float64)
            diff[..., 0] -= np.maximum(-a, 0)
            diff[..., 1] -= np.abs(a)
            diff[..., 2] -= np.maximum(a, 0)
            diff = (255*diff).astype(np.uint8)
            diff[~valid] = 0
            if valid.mean() < .3:
                diff = cv2.dilate(diff, np.ones((3, 3), np.uint8))
            caption = (f'{case["transition"]} | {sample_id} | {case["scene_type"]} | GTmed={case["median_gt_m"]:.2f}m | '
                       f'raw/fixed/model={case["raw_absrel"]:.4f}/{case["fixed_absrel"]:.4f}/{case["calibrated_absrel"]:.4f}')
            panel = panels([rgb, paint_depth(truth, valid, limit), paint_depth(raw, valid, limit),
                 paint_depth(fixed, valid, limit), paint_depth(calibrated, valid, limit), diff],
                 ['RGB', 'GT log depth', 'Raw (GT mask)', 'Fixed (GT mask)', name, 'Error delta: blue good'], caption)
            folder = output/'samples'/ds
            folder.mkdir(exist_ok=True, parents=True)
            safe = hashlib.sha256(f'{method}:{sample_id}'.encode()).hexdigest()[:16]
            path = folder/f'{safe}.png'
            panel.save(path)
            case['figure'] = str(path.relative_to(PROJECT))
            rendered[method].append(panel)
        for method, images in rendered.items():
            contact = Image.new('RGB', (1536, 240*len(images)), 'white')
            for n, image in enumerate(images):
                contact.paste(image, (0, 240*n))
            contact.save(output/f'{ds}_{method.split("/")[-1]}_samples.png')
    finally:
        if context is not None:
            context.close()
