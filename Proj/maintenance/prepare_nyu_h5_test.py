#!/usr/bin/env python3
"""Bounded NYU download -> extraction -> H5 conversion -> verified scratch cleanup.

Default ranges mode downloads only needed compressed ZIP members. Archive mode
downloads/checks whole official ZIPs, prefetches one, then removes each after use.
Never deletes the user's raw/ or original archive directories.
"""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import sys
import threading
import time
from urllib.request import Request, urlopen
import zipfile

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))
from download_nyu_test import RangeReader, selected_path, extract_member, write_json

# This release stamped the entire driver into H5 receipts. The concurrent
# downloader produces the same frames, so preserve those receipts on resume.
LEGACY_PIPELINE_HASH = 'fd7cb2e9bd64d06d639d557517082781a051f3b423b774b79728980860338d13'


def digest(path,kind='sha256'):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,kind).hexdigest()


def signature(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def resume_recipe(path, expected):
    if not path.exists():
        return expected
    previous = json.loads(path.read_text())
    if previous == expected:
        return previous
    legacy = {key: value for key, value in expected.items() if key != 'frame_recipe_version'}
    legacy['pipeline_sha256'] = LEGACY_PIPELINE_HASH
    if previous == legacy:
        return previous
    raise ValueError(f'Output recipe changed: {path}; use another output directory')


def timestamp(path):return float(Path(path).name[2:].split('-')[0])


def validate_h5(path,recipe=None):
    import h5py
    import numpy as np
    with h5py.File(path) as f:
        rgb,depth=f['rgb'][:],f['depth'][:]
        if rgb.shape!=(3,480,640) or rgb.dtype!=np.uint8:raise ValueError(f'Bad RGB {path}')
        if depth.shape!=(480,640) or depth.dtype!=np.float32 or not np.isfinite(depth).all() or (depth<0).any() or (depth>10).any():raise ValueError(f'Bad depth {path}')
        if f['sensor_valid'].shape!=(480,640) or f['sensor_valid'].dtype!=np.bool_:raise ValueError(f'Bad original-valid mask {path}')
        if recipe and f.attrs.get('recipe_sha256')!=recipe:raise ValueError(f'Changed preprocessing recipe: {path}')
        return dict(f.attrs)


def complete(directory,recipe):
    receipt=Path(directory)/'complete.json'
    if not receipt.exists():return False
    data=json.loads(receipt.read_text())
    if data['recipe_sha256']!=recipe:raise ValueError(f'Output identity changed: {directory}; use another output directory')
    for row in data['frames']:
        path=Path(directory)/row['file']
        if not path.exists() or digest(path)!=row['sha256']:return False
    return True


def convert_recording(source,output,toolbox,stride,recipe,stop=None,role='test'):
    import cv2
    import h5py
    import numpy as np
    from PIL import Image
    from depth_project.data.nyu_h5_preprocess import preprocess
    source,output=Path(source),Path(output)
    if complete(output,recipe):return json.loads((output/'complete.json').read_text())
    old_receipt=output/'complete.json'
    if old_receipt.exists():
        old=json.loads(old_receipt.read_text())
        for row in old['frames']:
            path=output/row['file']
            if path.exists() and digest(path)!=row['sha256']:
                raise ValueError(f'Output checksum changed; source retained: {path}')
    images=sorted(source.glob('r-*.ppm'),key=timestamp)
    depths=sorted(source.glob('d-*.pgm'),key=timestamp)
    if not images or not depths:raise ValueError(f'Incomplete source recording: {source}')
    times=np.array([timestamp(p) for p in images]);rows=[]
    skipped_frames=[]
    output.mkdir(parents=True,exist_ok=True)
    for index in range(0,len(depths),stride):
        if stop is not None and stop.is_set():raise InterruptedError('Preprocessing stopped; source files retained')
        depth_path=depths[index];when=timestamp(depth_path)
        insertion=int(np.searchsorted(times,when))
        candidates=[i for i in (insertion-1,insertion) if 0<=i<len(images)]
        nearest=min(candidates,key=lambda i:(abs(times[i]-when),-i))
        image_path=images[nearest];dest=output/f'{index+1:05d}.h5'
        if dest.exists():
            attrs=validate_h5(dest,recipe)
            if attrs['raw_rgb']!=image_path.name or attrs['raw_depth']!=depth_path.name:raise ValueError(f'Wrong source identity: {dest}')
        else:
            reason = None
            try:
                with Image.open(image_path) as image:
                    raw_rgb = np.array(image.convert('RGB'))
            except OSError as error:
                # ZIP CRC checks the archived bytes. A source image can itself
                # be undecodable. Filesystem errors still abort the run.
                if error.errno is not None:
                    raise
                reason = f'RGB decode failed: {error}'
            if reason is None:
                raw_depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
                if raw_depth is None:
                    reason = 'Depth decode failed'
            if reason is not None:
                skipped = {'depth_index': index+1, 'raw_rgb': image_path.name,
                           'raw_depth': depth_path.name, 'reason': reason,
                           'raw_rgb_sha256': digest(image_path),
                           'raw_depth_sha256': digest(depth_path)}
                skipped_frames.append(skipped)
                print(f'Skipped {source.name}/{dest.name} ({image_path.name}): {reason}', flush=True)
                continue
            rgb,depth,mask=preprocess(raw_depth,raw_rgb,toolbox,return_sensor_mask=True)
            temp=dest.with_suffix('.h5.part')
            with h5py.File(temp,'w') as f:
                f.create_dataset('rgb',data=np.ascontiguousarray(rgb.transpose(2,0,1)),compression='gzip',compression_opts=4,shuffle=True)
                f.create_dataset('depth',data=depth,compression='gzip',compression_opts=4,shuffle=True)
                f.create_dataset('sensor_valid',data=mask,compression='gzip',compression_opts=4)
                f.attrs.update(recipe_sha256=recipe,recording=source.name,role=role,depth_index=index+1,
                               rgb_timestamp=float(times[nearest]),depth_timestamp=when,
                               raw_rgb=image_path.name,raw_depth=depth_path.name,
                               raw_rgb_sha256=digest(image_path),raw_depth_sha256=digest(depth_path),
                               depth_unit='metres',depth_processing='NYU projection + official cross-bilateral filling',
                               depth_valid_pixels=int((depth>0).sum()))
            validate_h5(temp,recipe);temp.replace(dest)
        rows.append({'file':dest.name,'sha256':digest(dest),'depth_index':index+1,
                     'raw_rgb':image_path.name,'raw_depth':depth_path.name,
                     'rgb_timestamp':float(times[nearest]),'depth_timestamp':when})
    if not rows:
        raise ValueError(f'No decodable sampled frames: {source}')
    receipt={'schema':1,'recording':source.name,'role':role,'recipe_sha256':recipe,'stride':stride,
             'raw_rgb_frames':len(images),'raw_depth_frames':len(depths),'retained_frames':len(rows),
             'frames':rows,'skipped_frames':skipped_frames}
    write_json(output/'complete.json',receipt)
    if not complete(output,recipe):raise RuntimeError(f'Post-write verification failed: {output}')
    return receipt


def plan(split,catalog,archives,stride):
    rooms=set(split['nyu_video_test_rooms']);excluded=set(split['nyu_excluded_video_test_recordings'])
    if rooms!=set(split['groups']['nyuv2']['test']) or len(rooms)!=215:raise ValueError('Expected all 215 official test scenes')
    records={}
    for archive in catalog['archives']:
        for name,stats in archive['all_recordings'].items():
            group=re.sub(r'(?<=\d)[a-z]$','',name)
            if group in rooms and name not in excluded:
                if name in records:raise ValueError(f'Duplicate source recording: {name}')
                records[name]={'group':group,'archive':archive['archive'],**stats}
    if {r['group'] for r in records.values()}!=rooms:raise ValueError('Official raw archive coverage is incomplete')
    return {'rooms':sorted(rooms),'recordings':records,'excluded_recordings':sorted(excluded),
            'archives':[e for e in archives if e['name'] in {r['archive'] for r in records.values()}],
            'raw_rgb_frames':sum(r['rgb_images'] for r in records.values()),
            'raw_depth_frames':sum(r['depth_images'] for r in records.values()),
            'expected_h5_frames':sum((r['depth_images']+stride-1)//stride for r in records.values()),
            'selected_compressed_bytes':sum(r['compressed_bytes'] for r in records.values()),
            'selected_raw_bytes':sum(r['extracted_bytes'] for r in records.values())}


def cleanup_owned(directory,scratch):
    directory,scratch=Path(directory).resolve(),Path(scratch).resolve()
    if directory==scratch or not directory.is_relative_to(scratch) or not (directory/'.pipeline_owned.json').is_file():
        raise ValueError(f'Refusing to delete non-pipeline source directory: {directory}')
    shutil.rmtree(directory)


def download_archive(entry,destination,stop):
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        if destination.stat().st_size==entry['bytes'] and digest(destination,'md5')==entry['md5']:return destination
        raise ValueError(f'Conflicting downloaded archive: {destination}')
    part=destination.with_suffix('.zip.part')
    for attempt in range(5):
        start=part.stat().st_size if part.exists() else 0
        if start==entry['bytes']:break
        request=Request(entry['url'],headers={'Range':f'bytes={start}-','Accept-Encoding':'identity'})
        try:
            with urlopen(request,timeout=30) as response:
                if start and (response.status!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {start}-')):
                    raise RuntimeError('Server did not honor archive resume request')
                with part.open('ab' if start else 'wb') as f:
                    while chunk:=response.read(1024*1024):
                        if stop.is_set():raise InterruptedError('Download interrupted; partial archive retained')
                        f.write(chunk)
            if part.stat().st_size==entry['bytes']:break
        except (OSError,IOError):
            if stop.is_set() or attempt==4:raise
            time.sleep(min(2**attempt,8))
    if part.stat().st_size!=entry['bytes'] or digest(part,'md5')!=entry['md5']:
        raise ValueError(f'Archive MD5/size mismatch, retained for inspection: {part}')
    part.replace(destination);return destination


def materialize(output,manifest_root,info,recipe):
    import h5py
    from depth_project.io import file_hash
    from depth_project.data.video_splits import validate_rows
    from depth_project.data.nyu_projection import RGB_INTRINSICS
    rows=[];receipts=[];fx,fy,cx,cy=RGB_INTRINSICS
    for name,record in sorted(info['recordings'].items()):
        directory=output/name
        if not complete(directory,recipe):raise ValueError(f'Incomplete H5 recording: {name}')
        receipt=json.loads((directory/'complete.json').read_text());receipts.append(receipt)
        for previous,current in zip(receipt['frames'],receipt['frames'][1:]):
            if current['depth_index']-previous['depth_index']!=receipt['stride']:continue
            if current['rgb_timestamp']<=previous['rgb_timestamp']:continue
            path=directory/current['file'];prev=directory/previous['file']
            with h5py.File(path) as f:
                if int(f.attrs['depth_valid_pixels'])==0:continue
            rows.append({'id':f'nyuv2:{name}:h5_rgb:{path.stem}','dataset':'nyuv2','sequence':name,'camera':'h5_rgb',
                         'group':record['group'],'split':'test','previous_id':prev.stem,'current_id':path.stem,
                         'previous_rgb':str(prev.resolve()),'current_rgb':str(path.resolve()),'gt':str(path.resolve()),
                         'previous_gt':str(prev.resolve()),'depth_encoding':'nyu_h5','pairing':'adjacent_retained_h5',
                         'frame_index_gap':int(path.stem)-int(prev.stem),
                         'time_gap_s':current['rgb_timestamp']-previous['rgb_timestamp'],
                         'rgb_timestamp':current['rgb_timestamp'],'previous_timestamp':previous['rgb_timestamp'],
                         'depth_timestamp':current['depth_timestamp'],
                         'K':[[fx,0,cx],[0,fy,cy],[0,0,1]],'pose':None})
    write_json(output/'index.json',{'status':'complete','recipe_sha256':recipe,'rooms':info['rooms'],
              'recordings':len(receipts),'frames':sum(r['retained_frames'] for r in receipts),'pairs':len(rows),
              'skipped_decode_frames':sum(len(r.get('skipped_frames', [])) for r in receipts)})
    write_json(output/'data.json',{'schema':1,'samples':rows,'role':'NYU retained-frame video test; all215 scenes'})
    if manifest_root is None:return
    root=Path(manifest_root);manifest=json.loads((root/'data.json').read_text());protocol=json.loads((root/'protocol.json').read_text())
    if any(r['dataset'] not in ('nyuv2', 'tum') for r in manifest['samples']):
        raise ValueError('Video manifest permits only NYU H5 and TUM')
    kept=[r for r in manifest['samples'] if not (r['dataset']=='nyuv2' and r['split']=='test')]
    combined=kept+rows;validate_rows(combined,{})
    counts=dict(Counter(f'{r["dataset"]}/{r["split"]}' for r in combined))
    protocol.update(counts=counts,nyu_raw_test_ready=True,nyu_h5_test_root=str(output.resolve()),
                    nyu_h5_test_frames=sum(r['retained_frames'] for r in receipts),nyu_h5_test_recipe_sha256=recipe,
                    nyu_h5_test_time_gap_known=True)
    write_json(root/'protocol.json',protocol)
    manifest.update(samples=combined,counts=counts,pending_sources=[],protocol_sha256=file_hash(root/'protocol.json'))
    manifest['settings']['nyu_h5_test_root']=str(output.resolve())
    write_json(root/'data.json',manifest)
    splitpath=PROJECT/'storage/part3_b/video_split_v2.json';split=json.loads(splitpath.read_text())
    split['protocol_sha256']=file_hash(root/'protocol.json');write_json(splitpath,split)
    catalogpath=PROJECT/'storage/part3_b/nyu_raw_catalog_v2.json';catalog=json.loads(catalogpath.read_text())
    catalog['split_sha256']=file_hash(splitpath);write_json(catalogpath,catalog)
    summary_path=root/'summary.json'
    if summary_path.exists():
        summary=json.loads(summary_path.read_text())
        summary.update(counts=counts,nyu_pending_test_rooms=0,nyu_h5_video_test_images=sum(r['retained_frames'] for r in receipts),nyu_h5_video_test_pairs=len(rows))
        write_json(summary_path,summary)
    if root.resolve()==(PROJECT/'outputs/part3_b_video_v2').resolve():
        from audit_metric_video_split import main as audit_split
        from audit_metric_video_paths import main as audit_paths
        audit_split();audit_paths()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.home()/'Documents/Resources/Datasets/nyu_depth_v2')
    p.add_argument('--output',type=Path)
    p.add_argument('--split',type=Path,default=PROJECT/'storage/part3_b/video_split_v2.json')
    p.add_argument('--catalog',type=Path,default=PROJECT/'storage/part3_b/nyu_raw_catalog_v2.json')
    p.add_argument('--archives',type=Path,default=PROJECT/'storage/nyuv2_full_download_manifest.json')
    p.add_argument('--stride',type=int,default=5)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--range-workers',type=int,default=4,
                   help='Concurrent HTTP Range requests (1 disables read-ahead)')
    p.add_argument('--mode',choices=['ranges','archive'],default='ranges')
    p.add_argument('--plan',action='store_true')
    p.add_argument('--local-recordings',nargs='+',help='Offline parity/format check on existing raw; does not change test manifest or delete raw')
    p.add_argument('--no-materialize',action='store_true')
    a=p.parse_args()
    if a.stride<1 or a.workers<1 or a.range_workers<1:
        p.error('stride and worker counts must be positive')
    a.root=a.root.expanduser().resolve();output=a.output.expanduser().resolve() if a.output else a.root/'h5/test_video'
    if a.local_recordings and not a.output:p.error('Local checks require a separate --output directory')
    split=json.loads(a.split.read_text());catalog=json.loads(a.catalog.read_text());archives=json.loads(a.archives.read_text())['archives']
    info=plan(split,catalog,archives,a.stride)
    recipe_info={'schema':1,'stride':a.stride,'frame_recipe_version':1,
                 'projection_sha256':digest(PROJECT/'src/depth_project/data/nyu_projection.py'),
                 'preprocess_sha256':digest(PROJECT/'src/depth_project/data/nyu_h5_preprocess.py'),
                 'toolbox_sha256':digest(a.root/'toolbox/toolbox_nyu_depth_v2.zip'),
                 'boundary_sha256':signature({'groups':split.get('legacy_download_recipe_groups', split['groups']),
                                              'excluded':info['excluded_recordings']}),
                 'sync':'depth-primary; closest RGB timestamp; later image on exact tie',
                 'depth':'NYU original C++ cross-bilateral defaults, float32 metres',
                 'format':'rgb CHW uint8; depth HW float32; sensor_valid HW bool; original timestamps/source hashes'}
    recipe=signature(recipe_info)
    if a.plan:
        print(json.dumps({k:v for k,v in info.items() if k not in ('recordings','archives','rooms','excluded_recordings')},indent=2))
        print(f'{len(info["rooms"])} scenes, {len(info["recordings"])} recordings, output={output}; mode={a.mode}; preprocessing workers={a.workers}; Range workers={a.range_workers}; no downloads/writes')
        return
    from depth_project.data.nyu_h5_preprocess import load_cbf
    load_cbf(str(a.root/'toolbox/toolbox_nyu_depth_v2.zip'))
    toolbox=a.root/'toolbox/toolbox_nyu_depth_v2.zip'
    if a.local_recordings:
        for name in a.local_recordings:
            convert_recording(a.root/'raw'/name,output/name,toolbox,a.stride,recipe,role='parity_check')
        write_json(output/'recipe.json',recipe_info);return
    output.mkdir(parents=True,exist_ok=True)
    lock=(output/'.pipeline.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    recipe_info=resume_recipe(output/'recipe.json',recipe_info)
    recipe=signature(recipe_info)
    write_json(output/'recipe.json',recipe_info)
    write_json(output/'source_plan.json',info)
    scratch=a.root/'.nyu_h5_pipeline_v3';scratch.mkdir(parents=True,exist_ok=True)
    stop=threading.Event();jobs=deque()
    def interrupted(signum,frame):stop.set();raise KeyboardInterrupt
    previous_signals={s:signal.getsignal(s) for s in (signal.SIGINT,signal.SIGTERM)}
    signal.signal(signal.SIGINT,interrupted);signal.signal(signal.SIGTERM,interrupted)
    compute=ThreadPoolExecutor(max_workers=a.workers)
    downloader=ThreadPoolExecutor(max_workers=1)
    try:
        from threadpoolctl import threadpool_limits
        limits=threadpool_limits(limits=1)
    except ImportError:limits=nullcontext()
    ready={n for n in info['recordings'] if complete(output/n,recipe)}
    ready_lock=threading.Lock()
    pending=[e for e in info['archives'] if any(r['archive']==e['name'] and n not in ready for n,r in info['recordings'].items())]
    future=None
    try:
        with limits:
            for index,entry in enumerate(pending):
                owned_archive=scratch/'archives'/entry['name']
                if a.mode=='archive':
                    if future is None:future=downloader.submit(download_archive,entry,owned_archive,stop)
                    source=future.result();future=None
                    if index+1<len(pending):
                        nxt=pending[index+1];future=downloader.submit(download_archive,nxt,scratch/'archives'/nxt['name'],stop)
                else:source=RangeReader(entry['url'],entry['bytes'],workers=a.range_workers)
                print(f'Archive {index+1}/{len(pending)}: {entry["name"]}',flush=True)
                with (source if a.mode=='ranges' else nullcontext()), zipfile.ZipFile(source) as archive:
                    selected={}
                    for member in archive.infolist():
                        found=selected_path(member,set(info['rooms']),excluded=set(info['excluded_recordings']))
                        if not found:continue
                        relative,_=found;name=relative.parts[0]
                        if name not in info['recordings'] or name in ready:continue
                        if relative.name.startswith(('r-','d-')) and relative.suffix in ('.ppm','.pgm'):
                            selected.setdefault(name,[]).append((member,relative))
                    def finish(stage,name):
                        receipt=convert_recording(stage,output/name,toolbox,a.stride,recipe,stop)
                        cleanup_owned(stage,scratch)
                        with ready_lock:ready.add(name)
                        print(f'Completed {name}: {receipt["retained_frames"]} H5 frames; temporary raw removed',flush=True)
                    for name,members in selected.items():
                        while len(jobs)>=a.workers:jobs.popleft().result()
                        if a.mode=='ranges':
                            members.sort(key=lambda pair: pair[0].header_offset)
                            source.prefetch_through(members[-1][0].header_offset)
                        stage=scratch/'raw'/name
                        if stage.exists() and any(stage.iterdir()) and not (stage/'.pipeline_owned.json').is_file():
                            raise ValueError(f'Refusing to claim a pre-existing unowned directory: {stage}')
                        stage.mkdir(parents=True,exist_ok=True)
                        write_json(stage/'.pipeline_owned.json',{'recording':name,'archive':entry['name']})
                        for member,relative in members:
                            if stop.is_set():raise InterruptedError('Stopped during extraction')
                            # Extraction is only to pipeline-owned scratch, never user's raw/.
                            target=stage.joinpath(*relative.parts[1:])
                            if not target.resolve().is_relative_to(stage.resolve()):raise ValueError('Unsafe member')
                            if not target.exists() or target.stat().st_size!=member.file_size:
                                extract_member(archive,member,target)
                            else:
                                from download_nyu_test import crc
                                if crc(target)!=member.CRC:extract_member(archive,member,target)
                        expected=info['recordings'][name]
                        if len(list(stage.glob('r-*.ppm')))!=expected['rgb_images'] or len(list(stage.glob('d-*.pgm')))!=expected['depth_images']:
                            raise ValueError(f'Raw file inventory mismatch: {name}')
                        jobs.append(compute.submit(finish,stage,name))
                    while jobs:jobs.popleft().result()
                for name,r in info['recordings'].items():
                    if r['archive']==entry['name'] and name not in ready:raise ValueError(f'Missing output {name}')
                if a.mode=='archive':owned_archive.unlink()
            materialize(output,None if a.no_materialize else PROJECT/'outputs/part3_b_video_v2',info,recipe)
            write_json(output/'pipeline_status.json',{'status':'complete','recipe_sha256':recipe})
    except BaseException:
        stop.set();write_json(output/'pipeline_status.json',{'status':'interrupted_or_failed','recipe_sha256':recipe,'temporary_sources':'retained for resume'})
        raise
    finally:
        stop.set();compute.shutdown(wait=True,cancel_futures=True);downloader.shutdown(wait=True,cancel_futures=True)
        for sig,handler in previous_signals.items():signal.signal(sig,handler)
        lock.close()


if __name__=='__main__':main()
