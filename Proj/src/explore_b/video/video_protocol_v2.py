"""Final NYU scene / TUM recording splits; leave historical experiments intact."""
import argparse
import gzip
from collections import Counter
import json
from pathlib import Path
import random
import re

from depth_project.io import file_hash, read_json, write_json
from depth_project.paths import PROJECT
from depth_project.data.video_splits import validate_rows
from depth_project.data.tum import prepare_tum

DEFAULT_OUTPUT = PROJECT / 'outputs/part3_b_video_v2'
DATASETS = Path.home() / 'Documents/Resources/Datasets'
DEFAULT_STORAGE = PROJECT / 'storage/part3_b'
DEFAULT_SOURCE = DEFAULT_STORAGE / 'nyu_video_seed.json.gz'


def physical_scene(name):
    return re.sub(r'(?<=\d)[a-z]$', '', name)


def divide(groups, seed=2026, dev_fraction=.2):
    ordered = sorted(set(groups))
    random.Random(seed).shuffle(ordered)
    n = max(1, min(len(ordered)-1, round(len(ordered)*dev_fraction)))
    return sorted(ordered[n:]), sorted(ordered[:n])


def build(source, calibration_protocol, output, seed=2026, storage=DEFAULT_STORAGE):
    with gzip.open(source, 'rt', encoding='utf-8') as stream:
        old = json.load(stream)
    cp = json.loads(calibration_protocol.read_text())
    mat_train_ids = sorted(cp['fit_ids']+cp['validation_ids'])
    scenes = {int(k): physical_scene(v) for k,v in cp['scenes'].items()}
    # Verified against MAT rawRgbFilenames: these label names are aliases of
    # the same Raw bookstore, which also supplies official static test images.
    aliases = {'bookstore_0000':'bookstore_0001','bookstore_0002':'bookstore_0001',
               'living_room_0000':'bedroom_0010'}
    scenes = {i:aliases.get(name,name) for i,name in scenes.items()}
    official_train_rooms = {physical_scene(cp['scenes'][str(i)]) for i in mat_train_ids}
    nyu_test_rooms = {scenes[i] for i in cp['test_ids']}
    assert len(official_train_rooms) == 249 and len(nyu_test_rooms) == 215
    excluded_mat_train_ids = [i for i in mat_train_ids if scenes[i] in nyu_test_rooms]
    eligible_mat_train_ids = [i for i in mat_train_ids if i not in excluded_mat_train_ids]
    nyu_train_rooms = {scenes[i] for i in eligible_mat_train_ids}
    assert not nyu_train_rooms & nyu_test_rooms
    # User expanded the benchmark to all official test scenes on 2026-11-18.
    nyu_video_test_rooms = sorted(nyu_test_rooms)
    train, dev = divide(nyu_train_rooms, seed)
    nyu_map = {g: split for split, groups in [('train',train),('dev',dev),('test',sorted(nyu_test_rooms))] for g in groups}
    old_nyu = [dict(r) for r in old['samples'] if r['dataset']=='nyuv2']
    for r in old_nyu:
        r['group'] = physical_scene(r['group'])
        if r['group'] not in nyu_train_rooms:
            raise ValueError(f'H5 training sample outside official NYU training rooms: {r["group"]}')
        r['split'] = nyu_map[r['group']]
    settings = dict(old['settings'])
    tum_root = DATASETS / 'TUM-RGBD'
    ordinary_names = sorted(p.name for p in (tum_root/'sequences').iterdir()
                            if p.is_dir() and (p/'rgb.txt').is_file() and (p/'depth.txt').is_file()
                            and not any(x in p.name for x in ('validation','calibration','checkerboard')))
    tum_train, tum_dev = divide(ordinary_names, seed)
    tum_map = {g:split for split,gs in [('train',tum_train),('dev',tum_dev)] for g in gs}
    ordinary, rejected = prepare_tum(tum_root/'sequences', settings, {})
    for r in ordinary:
        r['split'] = tum_map[r['sequence']]
    test_root = tum_root/'official_validation/sequences'
    tum_test_names = sorted(p.name for p in test_root.iterdir() if p.is_dir() and (p/'rgb.txt').is_file())
    if len(tum_test_names) != 33:
        raise ValueError('Expected all 33 official TUM validation recordings')
    test_rows, test_rejected = prepare_tum(test_root, settings, {}, include_validation=True)
    for r in test_rows:
        r['split'] = 'test'
        r['empty_gt_policy'] = 'skip depth metric if GT mask empty; retain recording identity'
    assert not set(ordinary_names) & set(tum_test_names)
    video_root=DATASETS/'nyu_depth_v2/h5/test_video'
    video_rows=[]
    if (video_root/'index.json').exists():
        video_index=json.loads((video_root/'index.json').read_text())
        if video_index.get('status')=='complete' and set(video_index['rooms'])==nyu_test_rooms:
            video_rows=json.loads((video_root/'data.json').read_text())['samples']
            if any(r['group'] not in nyu_test_rooms or r['split']!='test' for r in video_rows):
                raise ValueError('Prepared NYU H5 test crosses official boundaries')
    rows = old_nyu + ordinary + test_rows + video_rows
    validate_rows(rows, {})
    final_calibration = [i for i in eligible_mat_train_ids if nyu_map[scenes[i]] == 'train']
    dev_static = [i for i in eligible_mat_train_ids if nyu_map[scenes[i]] == 'dev']
    assert not {scenes[i] for i in final_calibration} & (set(dev)|nyu_test_rooms)
    h5_root = Path(settings['nyu_h5_root'])
    h5_images = {s: sorted((h5_root/s).rglob('*.h5')) for s in ('train','val')}
    if len(h5_images['val']) != 654:
        raise ValueError('Expected all 654 H5 official static test images')
    test_anchors = [{'mat_id':i,'scene':scenes[i],'split':'test',
                     'rgb':str(path.resolve()),'gt':str(path.resolve()),
                     'depth_encoding':'nyu_h5','previous_rgb':None,
                     'role':'static test only; no temporal pairing by H5 index'}
                    for i,path in zip(sorted(cp['test_ids']),h5_images['val'])]
    image_counts = Counter()
    for path in h5_images['train']:
        room = physical_scene(path.parent.name)
        if room not in nyu_train_rooms:
            raise ValueError(f'H5 image outside official train boundary: {path}')
        image_counts[nyu_map[room]] += 1
    image_counts['test_static'] = len(test_anchors)
    # Raw video paths are source declarations, not fabricated executable RGB/GT pairs.
    pending = [] if video_rows else [{'dataset':'nyuv2','split':'test','group':g,
                'raw_directory':str(DATASETS/'nyu_depth_v2/raw'/g),
                'status':'requires raw download and RGB/depth synchronization + projection',
                'pairing':'consecutive retained H5 samples within a raw recording; never pair MAT IDs by index'}
               for g in nyu_video_test_rooms]
    counts = dict(sorted(Counter(f'{r["dataset"]}/{r["split"]}' for r in rows).items()))
    group_map = {'nyuv2':{'train':train,'dev':dev,'test':sorted(nyu_test_rooms)},
                 'tum':{'train':tum_train,'dev':tum_dev,'test':tum_test_names}}
    protocol = {'schema':2,'name':'unidepth_metric_fusion_video_v2','seed':seed,
                'split_unit':{'nyuv2':'physical room; all suffix variants stay together',
                              'tum':'complete recording; ordinary and official validation are different recordings'},
                'development_fraction':{'nyuv2':.2,'tum':.2},'groups':group_map,'counts':counts,
                'frontend':'unidepthv2','input':'strict independent previous/current RGB',
                'source_sha256':file_hash(source),'official_calibration_protocol_sha256':file_hash(calibration_protocol),
                'fusion_calibration_ids':final_calibration,
                'fusion_calibration_excluded_dev_rooms':dev,
                'nyu_static_dev_ids':dev_static,'static_test_ids':sorted(cp['test_ids']),
                'static_full795_experiment':'historical standalone experiment only; its scale must not enter new fusion-dev',
                'per_dataset_calibration_rule':'fit on that dataset train only; dev may select methods; test never selects/fits',
                'benchmark':{'nyuv2':'all 215 official test rooms for video; full 654 static test retained; raw-video test pending preparation',
                             'tum':'all 33 official validation recordings; exclude from all fitting and selection'},
                'nyu_h5_time_gap_known':False,'nyu_raw_test_ready':bool(video_rows),
                'nyu_h5_test_root':str(video_root),
                'nyu_video_test_rooms':nyu_video_test_rooms,
                'nyu_mat_scene_aliases':aliases,
                'nyu_excluded_mat_train_ids':excluded_mat_train_ids,
                'nyu_excluded_video_test_recordings':['bookstore_0001'+c for c in 'defghij'],
                'nyu_video_test_mat_ids':[i for i in sorted(cp['test_ids']) if scenes[i] in nyu_video_test_rooms],
                'nyu_reserved_unused_test_rooms':sorted(nyu_test_rooms-set(nyu_video_test_rooms)),
                'nyu_h5_images':dict(image_counts),
                'nyu_h5_official_boundary_counts':{'official_train':len(h5_images['train']),
                                                  'official_test_static':len(h5_images['val']),
                                                  'official_test_video_pairs':0},
                'tum_empty_gt_policy':'GT=0 is not supervision; skip empty-GT depth scoring without inventing GT',
                'old_checkpoint_reuse':'old A/B fusion checkpoints and old fusion calibration are invalid for this split',
                'history_policy':'diagnostic folders and historical evaluation discovery do not define splits',
                'frame_pair_policy':'same recording and split for both RGB frames; train/test GT never mixed',
                'nyu_raw_test_sources':pending}
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/'protocol.json',protocol)
    manifest = {'schema':1,'settings':{**settings,'seed':seed,'dev_fraction':.2},
                'history':{},'scene_groups':{},'reports':{'metric_protocol':str(output/'protocol.json')},
                'counts':counts,'samples':rows,'protocol_sha256':file_hash(output/'protocol.json'),
                'pending_sources':pending,'static_test_anchors':test_anchors,
                'test_label':'NYU official test rooms + TUM official validation recordings; no historical diagnostic grouping'}
    write_json(output/'data.json',manifest)
    write_json(output/'nyu_static_test.json',{'schema':1,'samples':test_anchors,'count':len(test_anchors),
               'note':'Official H5/MAT static test; not a two-frame video manifest'})
    split_record={'schema':1,'seed':seed,'official_mat_train_ids':mat_train_ids,
                  'mat_test_ids':sorted(cp['test_ids']),'mat_id_to_scene':{str(k):v for k,v in scenes.items()},
                  'groups':group_map,'legacy_download_recipe_groups':old['legacy_download_recipe_groups'],
                  'calibration_train_ids':final_calibration,'nyu_static_dev_ids':dev_static,
                  'nyu_video_test_rooms':nyu_video_test_rooms,
                  'nyu_mat_scene_aliases':aliases,
                  'nyu_excluded_mat_train_ids':excluded_mat_train_ids,
                  'nyu_excluded_video_test_recordings':['bookstore_0001'+c for c in 'defghij'],
                  'nyu_reserved_unused_test_rooms':sorted(nyu_test_rooms-set(nyu_video_test_rooms)),
                  'protocol_sha256':file_hash(output/'protocol.json')}
    write_json(storage/'video_split_v2.json',split_record)
    catalog_path=storage/'nyu_raw_catalog_v2.json'
    if catalog_path.exists():
        catalog=json.loads(catalog_path.read_text())
        allowed=set(nyu_video_test_rooms)
        excluded=set(protocol['nyu_excluded_video_test_recordings'])
        for archive in catalog['archives']:
            selected={n:d for n,d in archive['all_recordings'].items()
                      if physical_scene(n) in allowed and n not in excluded}
            archive.update(rooms=sorted({physical_scene(n) for n in selected}),
                           members=sum(d['rgb_images']+d['depth_images'] for d in selected.values()))
            for key in ('rgb_images','depth_images','compressed_bytes','extracted_bytes'):
                archive[key]=sum(d[key] for d in selected.values())
        catalog.update(rooms=nyu_video_test_rooms,excluded_recordings=sorted(excluded),
                       split_sha256=file_hash(storage/'video_split_v2.json'),
                       selection_scope='RGB/depth members only; all215 official test rooms; bookstore training recordings excluded')
        for key in ('rgb_images','depth_images','extracted_bytes'):
            catalog[key]=sum(a[key] for a in catalog['archives'])
        catalog['compressed_member_bytes']=sum(a['compressed_bytes'] for a in catalog['archives'])
        write_json(catalog_path,catalog)
    summary={'counts':counts,'groups':{d:{s:len(gs) for s,gs in v.items()} for d,v in group_map.items()},
             'calibration_images':len(final_calibration),'static_dev_images':len(dev_static),
             'nyu_h5_images':dict(image_counts),
             'nyu_h5_sequence_directories':len({p.parent for p in h5_images['train']}),
             'nyu_pending_test_rooms':len(pending),'rejections':{'ordinary':rejected,'validation':test_rejected}}
    write_json(output/'summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    p.add_argument('--calibration-protocol', type=Path,
                   default=PROJECT / read_json(PROJECT / 'configs/explore_b/nyu_mat.json')['output']
                   / 'protocol.json')
    p.add_argument('--storage',type=Path,default=DEFAULT_STORAGE)
    p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--seed',type=int,default=2026)
    a=p.parse_args();build(a.source,a.calibration_protocol,a.output,a.seed,a.storage)


if __name__=='__main__':
    main()
