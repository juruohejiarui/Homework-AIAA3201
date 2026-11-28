"""Run with PYTHONPATH=Proj/src python -m depth_project.baselines.run --stage all.

Fresh inference delegates to the existing course implementation and official model
helpers. Each invocation records provenance; output identity is pinned by course code.
"""
import argparse
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone

import cv2
import numpy as np

from depth_project.course.common import read
from depth_project.course.experiments import prepare, video
from depth_project.io import file_hash, write_json
from depth_project.paths import PROJECT


def audit(root, config):
    reference = PROJECT/config['reference']
    source = reference/'source/davis_rollercoaster.mp4'
    official = PROJECT/'third_party/Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4'
    assert file_hash(source) == file_hash(official), 'Official video differs'
    dest = root/'source/davis_rollercoaster.mp4'
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        shutil.copy2(source, dest)
    prepare(root)
    a, b = np.load(root/'video/frames.npz'), np.load(reference/'video/frames.npz')
    assert np.array_equal(a['frames'], b['frames'])
    assert np.array_equal(a['source_indices'], b['source_indices'])
    assert float(a['fps']) == float(b['fps']) == 24.
    assert a['frames'].shape == (70, 360, 640, 3)
    identities = {}
    for name in ('da2', 'vda'):
        record = read(reference/'video'/name/'identity.json')
        checks = {}
        for path, digest in record['files'].items():
            p = PROJECT/path
            checks[path] = p.exists() and file_hash(p) == digest
        identities[name] = checks
    # Modified unrelated adapters are reported, rather than silently equated.
    write_json(root/'cache_audit.json', {
        'source_official_sha256': file_hash(source), 'decoded_rgb_exact': True,
        'frame_ids_exact': True, 'reference_identity_current_file_checks': identities,
        'reference_prediction_hashes': {n: file_hash(reference/'video'/n/'predictions.npy') for n in identities},
        'historical_report_video_hash_matches': file_hash(reference/'video/rgb_da2_vda.mp4') == file_hash(PROJECT/'reports/course_part1_part2/video/rgb_da2_vda.mp4')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(PROJECT/'configs/baselines/rollercoaster.json'))
    parser.add_argument('--stage', choices=['audit', 'infer', 'evaluate', 'all'], default='all')
    parser.add_argument('--model', choices=['da2', 'vda'])
    args = parser.parse_args()
    config = read(args.config)
    # The reused course runner implements this locked course inference protocol.
    assert (config['max_len'], config['max_res'], config['input_size'], config['precision']) == (100, 640, 518, 'fp16 autocast')
    np.random.seed(config['seed'])
    root = PROJECT/'outputs/baselines'/config['run']
    root.mkdir(parents=True, exist_ok=True)
    if args.stage in ('audit', 'all'):
        audit(root, config)
    if args.stage in ('infer', 'all'):
        import torch
        from depth_project.course.efficiency import measure
        torch.set_num_threads(4)
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable: run inference outside device-restricted sandbox')
        for name in [args.model] if args.model else ['da2', 'vda']:
            exists = (root/'video'/name/'predictions.npy').exists()
            video(root, name)
            measure(root, name)
            current = np.load(root/'video'/name/'predictions.npy')
            previous = np.load(PROJECT/config['reference']/'video'/name/'predictions.npy')
            write_json(root/f'comparison_{name}.json', {
                'execution': 'reused this run' if exists else 'fresh full-clip inference',
                'utc': datetime.now(timezone.utc).isoformat(),
                'shape': list(current.shape), 'dtype': str(current.dtype),
                'finite': bool(np.isfinite(current).all()), 'min': float(current.min()), 'max': float(current.max()),
                'reference_exact': bool(np.array_equal(current, previous)),
                'reference_mae': float(np.abs(current-previous).mean()),
                'reference_max_abs': float(np.abs(current-previous).max()),
                'new_sha256': file_hash(root/'video'/name/'predictions.npy')})
        versions = {n: subprocess.check_output(['git', '-C', str(PROJECT/'third_party'/n), 'rev-parse', 'HEAD'], text=True).strip() for n in ['Depth-Anything-V2', 'Video-Depth-Anything']}
        write_json(root/'environment.json', {'python': sys.version, 'platform': platform.platform(),
                   'torch': torch.__version__, 'cuda': torch.version.cuda,
                   'opencv': cv2.__version__, 'numpy': np.__version__,
                   'gpu': torch.cuda.get_device_name(), 'official_commits': versions,
                   'config': config, 'config_sha256': file_hash(args.config),
                   'source_hashes': {str(p.relative_to(PROJECT)): file_hash(p) for p in sorted((PROJECT/'src/depth_project/baselines').glob('*.py'))}})
    if args.stage in ('evaluate', 'all'):
        from depth_project.baselines.temporal import evaluate
        evaluate(root, config)


if __name__ == '__main__':
    main()
