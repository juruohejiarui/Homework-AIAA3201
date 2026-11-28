"""Reproduce the historical MAT-overlap scale for the previous video protocol.

The current H5/TUM frame fitting entry point is explore_b.video.run fit-scale.
"""
import argparse
import json
from pathlib import Path

import h5py

from explore_b.static.nyu_mat import fit, pinned, scene_split, score
from explore_b.static.prediction_cache import valid_map
from depth_project.io import file_hash, read_json, write_json
from depth_project.paths import PROJECT


def run(model, root=None, static_root=None):
    root=Path(root) if root is not None else PROJECT/'outputs/part3_b_video_v2'
    if static_root is None:
        static_root = PROJECT / read_json(PROJECT / 'configs/explore_b/nyu_mat.json')['output']
    static_root = Path(static_root)
    protocol_path=root/'protocol.json'
    protocol=json.loads(protocol_path.read_text())
    original = read_json(static_root / 'protocol.json')
    aliases=protocol.get('nyu_mat_scene_aliases',{})
    scenes={int(k):aliases.get(v,v) for k,v in original['scenes'].items()}
    ids=protocol['fusion_calibration_ids']
    assert not {scenes[i] for i in ids} & set(protocol['fusion_calibration_excluded_dev_rooms'])
    if model != 'unidepthv2':
        raise ValueError('The active video calibration uses UniDepthV2')
    predictions = static_root / 'development_predictions'
    source_identity=predictions.parent/'identity.json'
    output=root/'calibration'/model
    output.mkdir(parents=True,exist_ok=True)
    for i in ids:
        valid_map(predictions/f'{i:04d}.npy')
    a,b=scene_split(ids,scenes,2026,.2)
    record={'model':model,'role':'fusion-train-only calibration; not official full-795 static calibration',
            'protocol_sha256':file_hash(protocol_path),'raw_identity_sha256':file_hash(source_identity),
            'fit_ids':a,'validation_ids':b,'final_fit_ids':ids,
            'methods':['median','log_bias'],'selection_metric':'inner validation abs_rel',
            'prediction_hashes':{str(i):file_hash(predictions/f'{i:04d}.npy') for i in ids}}
    pinned(output/'identity.json',record)
    with h5py.File(PROJECT/'data/nyuv2/nyu_depth_v2_labeled.mat') as source:
        candidates={k:v for k,v in fit(a,predictions,source).items() if k in record['methods']}
        metrics,rows=score(b,predictions,source,{'raw':1.,**candidates})
        selected=min(record['methods'],key=lambda k:metrics[k]['abs_rel'])
        selection={'method':selected,'inner_fit_scales':candidates,'validation':metrics}
        pinned(output/'selection.json',selection)
        final=fit(ids,predictions,source)
    frozen={'model':model,'scale':final[selected],'method':selected,
            'scales':{k:final[k] for k in record['methods']},'development_count':len(ids),
            'identity_sha256':file_hash(output/'identity.json'),
            'selection_sha256':file_hash(output/'selection.json')}
    pinned(output/'frozen_scale.json',frozen)
    write_json(output/'validation_per_image.json',rows)
    print(json.dumps(frozen,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=('unidepthv2',),default='unidepthv2')
    p.add_argument('--protocol-root',type=Path,default=PROJECT/'outputs/part3_b_video_v2')
    p.add_argument('--static-root', type=Path, help='NYU MAT run to read raw development predictions from')
    args=p.parse_args()
    run(args.model, args.protocol_root, args.static_root)


if __name__=='__main__':
    main()
