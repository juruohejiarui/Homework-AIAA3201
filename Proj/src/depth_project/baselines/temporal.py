"""RGB-flow proxy diagnostics, without depth GT, camera poses or per-frame fitting."""
import time

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from depth_project.course.common import color, csv_file, panel
from depth_project.course.delivery import movie
from depth_project.io import file_hash, write_json
from depth_project.paths import PROJECT


def grid(shape):
    y, x = np.indices(shape, dtype=np.float32)
    return np.stack([x, y], -1)


def sample(value, coordinates):
    return cv2.remap(value.astype(np.float32), coordinates[..., 0].astype(np.float32),
                     coordinates[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def inside(coordinates, shape):
    h, w = shape
    return (np.isfinite(coordinates).all(-1) & (coordinates[..., 0] >= 0)
            & (coordinates[..., 0] <= w-1) & (coordinates[..., 1] >= 0)
            & (coordinates[..., 1] <= h-1))


def consistent(forward, backward, alpha, beta):
    """Mask lives on forward's source grid; gather backward at x+forward(x)."""
    q = grid(forward.shape[:2])+forward
    back = sample(backward, q)
    return (inside(q, forward.shape[:2]) & np.isfinite(forward).all(-1)
            & np.isfinite(back).all(-1)
            & (np.sum((forward+back)**2, -1) <= alpha*(np.sum(forward**2, -1)+np.sum(back**2, -1))+beta))


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Empty/nonfinite valid diagnostic distribution')
    return {'mean': float(values.mean()), 'median': float(np.median(values)),
            'p95': float(np.percentile(values, 95)), 'max': float(values.max()), 'min': float(values.min()),
            'zero_fraction': float(np.mean(values == 0))}


def evaluate(root, config):
    started = time.perf_counter()
    cv2.setNumThreads(4)
    source = np.load(root/'video/frames.npz')
    rgb, fps = source['frames'], float(source['fps'])
    n, h, w, _ = rgb.shape
    assert np.array_equal(source['source_indices'], np.arange(n))
    pred = {k: np.load(root/'video'/k/'predictions.npy') for k in ['da2', 'vda']}
    normalized, scales = {}, {}
    for k, d in pred.items():
        if d.shape != (n, h, w) or d.dtype != np.float32 or not np.isfinite(d).all():
            raise ValueError(f'Invalid {k} predictions')
        p5, p95 = np.percentile(d, config['scale_percentiles'])
        if p95-p5 <= 1e-8:
            raise ValueError('Degenerate robust scale')
        normalized[k] = ((d-p5)/(p95-p5)).astype(np.float32)  # no clipping: retain outlier flicker
        scales[k] = {'p5': float(p5), 'p95': float(p95), 'range': float(p95-p5),
                     'normalized_min': float(normalized[k].min()), 'normalized_max': float(normalized[k].max())}
    flow_path = root/'rgb_flow.npz'
    if flow_path.exists():
        flow = np.load(flow_path)
        assert str(flow['rgb_sha256']) == file_hash(root/'video/frames.npz')
        assert str(flow['flow_config']) == repr(config['flow'])
        f, b = flow['forward'], flow['backward']
    else:
        gray = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in rgb]
        f, b = [], []
        for i in range(n-1):
            f.append(cv2.calcOpticalFlowFarneback(gray[i], gray[i+1], None, **config['flow']))
            b.append(cv2.calcOpticalFlowFarneback(gray[i+1], gray[i], None, **config['flow']))
        f, b = np.stack(f), np.stack(b)
        np.savez_compressed(flow_path, forward=f, backward=b,
                            rgb_sha256=file_hash(root/'video/frames.npz'), flow_config=repr(config['flow']))
    valid_f = np.stack([consistent(x, y, config['fb_alpha'], config['fb_beta']) for x, y in zip(f, b)])
    valid_b = np.stack([consistent(y, x, config['fb_alpha'], config['fb_beta']) for x, y in zip(f, b)])
    g = grid((h, w))
    pairs, triples = [], []
    pair_values, triple_values = {k: [] for k in pred}, {k: [] for k in pred}
    maps = {k: [] for k in pred}
    trajectory_masks = []
    for i in range(n-1):
        q = g+f[i]
        mask = valid_f[i]
        if not mask.any():
            raise ValueError(f'No valid pair {i}')
        row = {'source_frame': i, 'target_frame': i+1, 'time_s': i/fps,
               'valid_pixels': int(mask.sum()), 'coverage': float(mask.mean())}
        for k, d in normalized.items():
            error = np.abs(sample(d[i+1], q)-d[i])
            values = error[mask]
            pair_values[k].append(values)
            maps[k].append(np.where(mask, error, np.nan))
            row[k+'_mean'] = float(values.mean())
            row[k+'_p95'] = float(np.percentile(values, 95))
        pairs.append(row)
    for i in range(1, n-1):
        prev, nxt = g+b[i-1], g+f[i]
        # Centered trajectories, both links must pass FB checks in both directions.
        mask = (valid_b[i-1] & valid_f[i]
                & (sample(valid_f[i-1], prev) >= .999)
                & (sample(valid_b[i], nxt) >= .999))
        photo_prev = np.abs(sample(rgb[i-1], prev)-rgb[i].astype(np.float32)).mean(-1)
        photo_next = np.abs(sample(rgb[i+1], nxt)-rgb[i].astype(np.float32)).mean(-1)
        mask &= (photo_prev <= config['trajectory_rgb_mae_max']) & (photo_next <= config['trajectory_rgb_mae_max'])
        trajectory_masks.append(mask)
        if not mask.any():
            raise ValueError(f'No reliable triple at {i}')
        row = {'previous_frame': i-1, 'center_frame': i, 'next_frame': i+1,
               'valid_pixels': int(mask.sum()), 'coverage': float(mask.mean())}
        for k, d in normalized.items():
            values = np.abs(sample(d[i-1], prev)-2*d[i]+sample(d[i+1], nxt))[mask]
            triple_values[k].append(values)
            row.update({k+'_'+s: v for s, v in stats(values).items()})
        triples.append(row)
    np.savez_compressed(root/'masks.npz', forward_valid=valid_f, backward_valid=valid_b,
                        trajectory_valid=np.stack(trajectory_masks))
    report = PROJECT/'reports/baselines'/config['run']
    report.mkdir(parents=True, exist_ok=True)
    summary = {'frames': n, 'fps': fps, 'pair_count': n-1, 'triple_count': n-2,
               'scales': scales, 'prediction_zero_fraction': {k: float(np.mean(v == 0)) for k, v in pred.items()}, 'pair_coverage': stats([r['coverage'] for r in pairs]),
               'triple_coverage': stats([r['coverage'] for r in triples]), 'models': {}}
    for k in pred:
        summary['models'][k] = {'pair_mean_distribution': stats([r[k+'_mean'] for r in pairs]),
                                'pair_pooled_pixels': stats(np.concatenate(pair_values[k])),
                                'triple_pooled_pixels': stats(np.concatenate(triple_values[k]))}
    summary['wall_seconds'] = time.perf_counter()-started
    for folder in [root, report]:
        csv_file(folder/'pairs.csv', pairs)
        csv_file(folder/'triples.csv', triples)
        write_json(folder/'metrics.json', summary)
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for k in pred:
        axes[0].plot(np.arange(n-1)/fps, [r[k+'_mean'] for r in pairs], label=k.upper())
        axes[1].plot(np.arange(1, n-1)/fps, [r[k+'_p95'] for r in triples], label=k.upper())
    axes[2].plot(np.arange(n-1)/fps, [r['coverage'] for r in pairs], label='pair FB')
    axes[2].plot(np.arange(1, n-1)/fps, [r['coverage'] for r in triples], label='RGB trajectory')
    for ax, label in zip(axes, ['Pair mean absolute difference', 'Trajectory second difference P95', 'Valid pixel coverage']):
        ax.set_ylabel(label); ax.legend(); ax.grid(alpha=.25)
    axes[2].set_xlabel('Source / center time (s), original 24 fps')
    fig.subplots_adjust(left=.14, right=.98, bottom=.08, top=.97, hspace=.18); fig.savefig(report/'curves.png', dpi=180); plt.close(fig)
    # Fresh standard renderer, shared inferno palette and each model's whole-clip P1/P99.
    paths = []
    for k, d in pred.items():
        path = root/'video'/k/'relative_depth.npz'
        np.savez_compressed(path, depths=d, kind='relative_inverse')
        paths.append(path)
    ranges = {k: np.percentile(d, config['display_percentiles']).tolist() for k, d in pred.items()}
    def panels():
        for i in range(n):
            pictures = [cv2.cvtColor(rgb[i], cv2.COLOR_RGB2BGR)]
            pictures += [color(pred[k][i], *ranges[k]) for k in pred]
            yield panel(pictures, [f'RGB frame {i:02d} / {n-1}; {fps:g} fps',
                        'DA-V2-S relative depth; bright=near',
                        'VDA-S relative depth; bright=near'], width=w, height=h)
    movie(report/'rgb_da2_vda.mp4', panels(), fps)
    write_json(report/'rgb_da2_vda.json', {'ranges_p1_p99': ranges, 'colormap': 'INFERNO',
               'per_frame_normalization': False, 'units': 'relative inverse; no common metric scale'})
    cases = [0, int(np.argmax([r['da2_mean'] for r in pairs])), int(np.argmax([r['vda_mean'] for r in pairs]))]
    cases = sorted(set(cases))
    for i in cases:
        fig, axes = plt.subplots(3, 5, figsize=(16, 8))
        for row, t in enumerate(range(max(0, i-1), max(0, i-1)+3)):
            axes[row, 0].imshow(rgb[t]); axes[row, 0].set_title(f'RGB frame {t}')
            for col, k in enumerate(pred, 1):
                lo, hi = np.percentile(pred[k], [1, 99])
                axes[row, col].imshow(pred[k][t], cmap='inferno', vmin=lo, vmax=hi)
                axes[row, col].set_title(k.upper()+' relative depth')
            pair = min(t, n-2)
            for col, k in enumerate(pred, 3):
                axes[row, col].imshow(maps[k][pair], cmap='magma', vmin=0, vmax=.15)
                axes[row, col].set_title(f'{k.upper()} residual {pair}->{pair+1}')
        for ax in axes.flat:
            ax.axis('off')
        fig.suptitle('Fixed clip scales; residual range 0..0.15, masked pixels white')
        fig.tight_layout(); fig.savefig(report/f'case_{i:03d}.png', dpi=150); plt.close(fig)
    # Local steel support/train boundary views at the unchanged clip display scales.
    rois = [(0, (120, 80, 360, 220)), (66, (200, 80, 440, 300))]
    for center, (x0, y0, x1, y1) in rois:
        fig, axes = plt.subplots(3, 3, figsize=(10, 8))
        for row, t in enumerate(range(max(0, center-1), max(0, center-1)+3)):
            axes[row, 0].imshow(rgb[t, y0:y1, x0:x1]); axes[row, 0].set_title(f'RGB frame {t}')
            for col, k in enumerate(pred, 1):
                lo, hi = np.percentile(pred[k], [1, 99])
                axes[row, col].imshow(pred[k][t, y0:y1, x0:x1], cmap='inferno', vmin=lo, vmax=hi)
                axes[row, col].set_title(k.upper()+' relative depth')
        for ax in axes.flat:
            ax.axis('off')
        fig.suptitle(f'ROI x=[{x0},{x1}), y=[{y0},{y1}); fixed clip P1/P99')
        fig.tight_layout(); fig.savefig(report/f'zoom_{center:03d}.png', dpi=160); plt.close(fig)
    write_json(report/'cases.json', {'source_pair_indices': cases, 'rois_center_xyxy': rois})
    print(summary, flush=True)
