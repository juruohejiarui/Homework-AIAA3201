"""Audit NYU physical/Raw aliases, calibration provenance and video split boundaries."""
import json
from pathlib import Path
import re
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))


def main():
    import h5py
    from depth_project.data.video_splits import validate_rows
    from depth_project.io import file_hash
    root=PROJECT/'outputs/part3_b_video_v2'
    m=json.loads((root/'data.json').read_text());p=json.loads((root/'protocol.json').read_text())
    split=json.loads((PROJECT/'storage/part3_b/video_split_v2.json').read_text())
    validate_rows(m['samples'],{})
    assert set(p['groups']) == {"nyuv2", "tum"}
    assert {r['dataset'] for r in m['samples']} == {"nyuv2", "tum"}
    assert m['protocol_sha256'] == file_hash(root/'protocol.json')
    test=set(p['groups']['nyuv2']['test'])
    assert len(test)==215 and set(p['nyu_video_test_rooms'])==test
    assert not p['nyu_reserved_unused_test_rooms']
    assert len(p['nyu_excluded_mat_train_ids'])==25
    assert len(p['fusion_calibration_ids'])==632 and len(p['nyu_static_dev_ids'])==138
    assert not set(p['fusion_calibration_ids'])&set(p['nyu_static_dev_ids'])
    assert len(m['pending_sources'])==(0 if p['nyu_raw_test_ready'] else 215)
    assert len(m['static_test_anchors'])==654
    with h5py.File(Path.home()/'Documents/Resources/Datasets/nyu_depth_v2/nyu_depth_v2_labeled.mat') as f:
        for i in p['fusion_calibration_ids']:
            raw=''.join(chr(int(c)) for c in f[f['rawRgbFilenames'][0,i-1]][:].ravel()).split('/')[0]
            group=re.sub(r'(?<=\d)[a-z]$','',raw)
            if raw.startswith('nyu_office_'):group='office_0000'
            assert group in set(p['groups']['nyuv2']['train']) and group not in test,(i,raw)
    for part,groups in p['groups']['tum'].items():assert all(('validation' in n)==(part=='test') for n in groups)
    assert len(p['groups']['tum']['test'])==33
    assert split['protocol_sha256']==file_hash(root/'protocol.json')
    result={'status':'passed','checks':['two input frames and physical groups do not cross splits',
            'all215 official NYU test scenes selected; no test scenes in train/dev',
            'actual MAT rawRgbFilenames checked for every calibration image',
            '25 aliased bookstore MAT-train images excluded;632 calibration train;138 static dev',
            'all33 TUM official validation recordings test;654 static NYU test preserved'],
            'calibration_train_images':632,'static_dev_images':138,'excluded_mat_train_images':25,
            'selected_test_scenes':215,'pending_raw_test_rooms':len(m['pending_sources']),
            'nyu_raw_test_ready':p['nyu_raw_test_ready'],'protocol_sha256':file_hash(root/'protocol.json')}
    (root/'split_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
