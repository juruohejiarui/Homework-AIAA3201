"""Map every H5 recording to the official Raw inventory and verify downloaded RGBs."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import re

import h5py
import numpy as np
from PIL import Image

from depth_project.data.nyu_projection import undistort

PROJECT=Path(__file__).resolve().parents[1]
SUPPLEMENT_IDS={
    'bathroom_0039':'1xBwO6qU8UCS69POJJ0-9luaG_1pS1khW',
    'bedroom_0076a':'1IFoci9kns6vOV833S7osV6c5HmGxZsBp',
    'living_room_0018':'1ysSeyiOiOI1EKr1yhmKy4jcYiXdgLP4f',
    'living_room_0019':'1QkHkK46VuKBPszB-mb6ysFp7VO92UgfB',
    'living_room_0020':'1g1Xc3urlI_nIcgWk8I-UaFXJHiKGzK6w',
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.home()/'Documents/Resources/Datasets/nyu_depth_v2')
    p.add_argument('--catalog',type=Path,default=PROJECT/'outputs/audits/nyu_h5_split_20261118/catalog/download_state/test_raw_v2/catalog.json')
    p.add_argument('--recordings',nargs='+',default=['bathroom_0050','bedroom_0116','kitchen_0029a'])
    p.add_argument('--output',type=Path,default=PROJECT/'outputs/audits/nyu_h5_split_20261118')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    split=json.loads((PROJECT/'storage/part3_b/video_split_v2.json').read_text())
    catalog=json.loads(a.catalog.read_text())
    inventory={}
    for archive in catalog['archives']:
        for name,data in archive['all_recordings'].items():
            if name in inventory: raise ValueError(f'Duplicate raw recording {name}')
            inventory[name]={'raw_archive':archive['archive'],**data}
    mapping=[]
    for scene in sorted((a.root/'h5/train').iterdir()):
        if not scene.is_dir():continue
        files=sorted(scene.glob('*.h5'));physical=re.sub(r'(?<=\d)[a-z]$','',scene.name)
        raw=inventory.get(scene.name)
        status='exact_recording_name_in_official_zip' if raw is not None else 'not_found_in_published_raw_parts'
        if raw is None:
            raw={'raw_archive':'','rgb_images':None,'depth_images':None,'compressed_bytes':None,'extracted_bytes':None}
        part=next(k for k,groups in split['groups']['nyuv2'].items() if physical in groups)
        assert part!='test'
        ids=[int(f.stem) for f in files]
        mapping.append({'h5_recording':scene.name,'physical_room':physical,'split':part,
                        'h5_images':len(files),'h5_first_id':min(ids),'h5_last_id':max(ids),
                        'index_gaps':','.join(map(str,sorted({b-a for a,b in zip(ids,ids[1:])}))),
                        'raw_mapping_status':status,
                        'bts_supplement_url':('https://drive.google.com/file/d/'+SUPPLEMENT_IDS[scene.name]+'/view') if scene.name in SUPPLEMENT_IDS else '',
                        **raw})
    with (a.output/'h5_raw_recordings.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(mapping[0]));w.writeheader();w.writerows(mapping)
    verified={}
    for name in a.recordings:
        rgbfiles=sorted((a.root/'raw'/name).glob('r-*.ppm'))
        depthfiles=sorted((a.root/'raw'/name).glob('d-*.pgm'))
        if not rgbfiles:raise ValueError(f'Raw recording not downloaded: {name}')
        assert len(rgbfiles)==inventory[name]['rgb_images']
        assert len(depthfiles)==inventory[name]['depth_images']
        rgb_times=np.array([float(p.name[2:].split('-')[0]) for p in rgbfiles])
        frames=[]
        for file in sorted((a.root/'h5/train'/name).glob('*.h5')):
            with h5py.File(file) as h: target=h['rgb'][:].transpose(1,2,0)
            depth_index=int(file.stem)-1
            if depth_index>=len(depthfiles):raise ValueError(f'H5 index exceeds raw depth count: {file}')
            depth_time=float(depthfiles[depth_index].name[2:].split('-')[0])
            index=int(np.argmin(np.abs(rgb_times-depth_time)))
            raw=np.array(Image.open(rgbfiles[index]).convert('RGB'))
            image=np.stack([undistort(raw[:,:,c].astype(float),'rgb') for c in range(3)],axis=2)
            image=np.clip(np.floor(image+.5),0,255).astype(np.uint8)
            exact=np.array_equal(image,target)
            frames.append({'h5':str(file),'raw_rgb':str(rgbfiles[index]),'raw_sorted_rgb_index_1based':index+1,
                           'raw_depth':str(depthfiles[depth_index]),'raw_sorted_depth_index_1based':depth_index+1,
                           'depth_timestamp':depth_time,'timestamp':float(rgb_times[index]),
                           'exact_rgb_after_undistortion':exact,
                           'mean_abs_difference_255':float(np.abs(image.astype(float)-target).mean())})
        verified[name]={'h5_images':len(frames),'raw_rgb_images':len(rgbfiles),
                        'raw_depth_images':len(depthfiles),
                        'exact_rgb_matches':sum(f['exact_rgb_after_undistortion'] for f in frames),'frames':frames}
        (a.output/f'frames_{name}.json').write_text(json.dumps(verified[name],indent=2))
        print(name,{k:v for k,v in verified[name].items() if k!='frames'},flush=True)
    matched=sum(x['raw_mapping_status']=='exact_recording_name_in_official_zip' for x in mapping)
    summary={'all_h5_recordings':len(mapping),'raw_recording_name_matches':matched,
             'not_found_in_published_raw_parts':[x['h5_recording'] for x in mapping if x['raw_mapping_status']!='exact_recording_name_in_official_zip'],
             'supplement_reference':'https://github.com/cleinc/bts/blob/master/tensorflow/README.md#preparation-for-training',
             'supplement_scope':'BTS lists 5 additional archive links for missing official multipart content; supplement contents not downloaded/verified here. bedroom_0076b source still not confirmed.',
             'h5_images':sum(x['h5_images'] for x in mapping),
             'groups':dict(Counter(x['split'] for x in mapping)),
             'verified_recordings':{k:{n:v for n,v in x.items() if n!='frames'} for k,x in verified.items()},
             'scope':'All H5 recording names looked up in official ZIP central directories; absent names explicitly listed, not guessed; RGB frame identity checked on downloaded recordings only',
             'preprocessing':'In checked recordings H5 stem is the 1-based sorted raw depth index; match nearest raw RGB timestamp to that depth, then undistort and round RGB to uint8. No timestamp is stored inside H5.',
             'depth_scope':'H5 depths already registered metric maps; Raw Kinect PGM is unregistered sensor data requiring projection, not the same stored array'}
    (a.output/'h5_raw_correspondence.json').write_text(json.dumps(summary,indent=2))
    if any(x['exact_rgb_matches']!=x['h5_images'] for x in verified.values()):
        raise RuntimeError('Some index-based RGB correspondences differ; inspect saved per-frame results')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
