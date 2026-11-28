"""Independent frame decoding, saved-array score and artifact integrity checks."""
import json
import shutil
import sys

import cv2
import numpy as np

from depth_project.baselines.temporal import grid, sample
from depth_project.course.common import read
from depth_project.io import file_hash, write_json
from depth_project.paths import PROJECT


def verify(root, report):
    rgb = np.load(root/'video/frames.npz')['frames']
    metrics = read(root/'metrics.json')
    with np.load(root/'rgb_flow.npz') as saved:
        flow = {k: saved[k] for k in ['forward', 'backward']}
    with np.load(root/'masks.npz') as saved:
        mask = {k: saved[k] for k in ['forward_valid', 'trajectory_valid']}
    checks = {}
    for k in ['da2', 'vda']:
        d = np.load(root/'video'/k/'predictions.npy')
        p5, p95 = np.percentile(d, [5, 95])
        d = ((d-p5)/(p95-p5)).astype(np.float32)
        pair_means, trajectory = [], []
        for i in range(len(d)-1):
            residual = np.abs(sample(d[i+1], grid(d.shape[1:])+flow['forward'][i])-d[i])
            pair_means.append(float(residual[mask['forward_valid'][i]].mean()))
        np.testing.assert_allclose(np.mean(pair_means), metrics['models'][k]['pair_mean_distribution']['mean'], rtol=1e-7)
        for i in range(1, len(d)-1):
            prev = sample(d[i-1], grid(d.shape[1:])+flow['backward'][i-1])
            nxt = sample(d[i+1], grid(d.shape[1:])+flow['forward'][i])
            trajectory.append(np.abs(prev-2*d[i]+nxt)[mask['trajectory_valid'][i-1]])
        np.testing.assert_allclose(np.percentile(np.concatenate(trajectory), [50, 95]),
                                   [metrics['models'][k]['triple_pooled_pixels'][s] for s in ['median', 'p95']], rtol=1e-7)
        checks[k] = {'recomputed_scores_match': True, 'fresh_vs_reference': read(root/f'comparison_{k}.json')}
    cap = cv2.VideoCapture(str(report/'rgb_da2_vda.mp4'))
    fps, errors, count = cap.get(cv2.CAP_PROP_FPS), [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        errors.append(float(np.abs(cv2.cvtColor(frame[44:404, :640], cv2.COLOR_BGR2RGB).astype(float)-rgb[count]).mean()))
        count += 1
    cap.release()
    assert count == 70 and fps == 24.
    assert max(errors) < 5.
    checks['video'] = {'decoded_frames': count, 'fps': fps, 'rgb_panel_max_compression_mae_255': max(errors),
                       'codec': 'H.264, yuv420p, crf18', 'frame_ids': '0..69, no padding/resampling'}
    checks['coverage'] = {'pairs_min_mean': [metrics['pair_coverage'][x] for x in ['min', 'mean']],
                          'triples_min_mean': [metrics['triple_coverage'][x] for x in ['min', 'mean']]}
    report.joinpath('records').mkdir(exist_ok=True)
    for name in ['environment.json', 'cache_audit.json', 'comparison_da2.json', 'comparison_vda.json', 'infer_da2.log', 'infer_vda.log', 'audit.log', 'tests.log', 'evaluate.log']:
        if (root/name).exists():
            shutil.copy2(root/name, report/'records'/name)
    shutil.copytree(root/'efficiency', report/'records/efficiency', dirs_exist_ok=True)
    checks['passed'] = True
    write_json(report/'verification.json', checks)
    # The evaluation source evolved after inference; keep both snapshots explicit.
    env = read(root/'environment.json')
    env['final_source_hashes'] = {str(p.relative_to(PROJECT)): file_hash(p) for p in sorted((PROJECT/'src/depth_project/baselines').glob('*.py'))}
    env['evaluation_source_note'] = 'source_hashes records inference-time snapshot; final_source_hashes records delivered source'
    write_json(root/'environment.json', env)
    shutil.copy2(root/'environment.json', report/'records/environment.json')
    manifest = {str(p.relative_to(PROJECT)): {'bytes': p.stat().st_size, 'sha256': file_hash(p)}
                for folder in [root, report] for p in sorted(folder.rglob('*')) if p.is_file() and p.name not in {'manifest.json', 'verification.log'}}
    write_json(report/'manifest.json', manifest)
    print(json.dumps(checks, indent=2))


if __name__ == '__main__':
    config = read(sys.argv[1] if len(sys.argv) > 1 else PROJECT/'configs/baselines/rollercoaster.json')
    verify(PROJECT/'outputs/baselines'/config['run'], PROJECT/'reports/baselines'/config['run'])
