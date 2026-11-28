#!/usr/bin/env python3
"""Raw-only NYU downloader. For cleanup and H5 conversion use prepare_nyu_h5_test.py.

No full 421-GB archive download: read ZIP directories and only test-room members.
Supports ZIP64, CRC validation, atomic member writes and resumable scene extraction.
Only standard-library modules are required. Run --plan for an offline preview.
"""
import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import IncompleteRead
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
from threading import Event
from urllib.request import Request, urlopen
import zipfile
import zlib

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = Path.home()/'Documents/Resources/Datasets/nyu_depth_v2'


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2)+'\n')
    temp.replace(path)


class RangeReader(io.RawIOBase):
    def __init__(self, url, size, block_size=4*1024*1024, opener=None, *, workers=1):
        if workers < 1:
            raise ValueError('Range workers must be positive')
        self.url, self.size, self.position = url, size, 0
        self.block_size = block_size
        self.cache = OrderedDict()
        self.opener = opener or urlopen
        self.transferred = 0
        self.workers = workers
        self.pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
        self.pending = {}
        self.prefetch_end = None
        self.stopping = Event()

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position

    def seek(self, offset, whence=0):
        position = offset if whence==0 else (self.position+offset if whence==1 else self.size+offset)
        if position < 0:
            raise ValueError('Negative seek')
        self.position = position
        return position

    def prefetch_through(self, offset):
        """Allow read-ahead through the last ZIP member header in this recording."""
        self.prefetch_end = offset // self.block_size
        for number, future in list(self.pending.items()):
            if future.done() or future.cancel():
                del self.pending[number]

    def close(self):
        self.stopping.set()
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)
        super().close()

    def fetch(self, number):
        start = number*self.block_size
        end = min(self.size,start+self.block_size)-1
        request = Request(self.url,headers={'Range':f'bytes={start}-{end}', 'Accept-Encoding':'identity',
                                           'User-Agent':'NYUv2-test-room-downloader/1.0'})
        for attempt in range(5):
            if self.stopping.is_set():
                raise InterruptedError('Range download stopped')
            try:
                with self.opener(request, timeout=20 if self.pool else 120) as response:
                    expected = f'bytes {start}-{end}/{self.size}'
                    if response.status != 206 or response.headers.get('Content-Range') != expected:
                        raise RuntimeError(f'Server must support exact HTTP ranges; expected {expected}, got {response.status} {response.headers.get("Content-Range")}. Refusing full-archive fallback.')
                    data = response.read(end-start+2)
                    if len(data) != end-start+1:
                        raise IOError('Incomplete HTTP range')
                return data
            except (OSError, IncompleteRead):
                if attempt == 4 or self.stopping.wait(min(2**attempt, 10)):
                    raise

    def block(self, number):
        if number in self.cache:
            self.cache.move_to_end(number)
            return self.cache[number]
        if self.pool is None:
            data = self.fetch(number)
        else:
            # ZIP seeks occasionally jump over members. Drop irrelevant prefetches
            # so the queue stays bounded, and leave the ZIP cursor in this thread.
            end = min(number + self.workers - 1, self.prefetch_end or 0)
            for index, future in list(self.pending.items()):
                if index != number and not number < index <= end:
                    if future.done() or future.cancel():
                        del self.pending[index]
            if number not in self.pending:
                self.pending[number] = self.pool.submit(self.fetch, number)
            for index in range(number + 1, end + 1):
                if len(self.pending) >= self.workers:
                    break
                if index not in self.pending and index not in self.cache:
                    self.pending[index] = self.pool.submit(self.fetch, index)
            data = self.pending.pop(number).result()
        self.transferred += len(data)
        self.cache[number] = data
        if len(self.cache)>4:
            self.cache.popitem(last=False)
        return data

    def read(self, size=-1):
        size = min(self.size-self.position, size if size>=0 else self.size-self.position)
        result = bytearray()
        while size>0:
            number, within = divmod(self.position,self.block_size)
            data = self.block(number)
            count = min(size,len(data)-within)
            if count <= 0: raise IOError('No progress in range reader')
            result.extend(data[within:within+count])
            self.position += count
            size -= count
        return bytes(result)


def selected_path(member, test_rooms, recordings=None, excluded=()):
    path = PurePosixPath(member.filename)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'Unsafe ZIP path: {path}')
    if stat.S_ISLNK(member.external_attr >> 16):
        raise ValueError(f'Symlinks are not supported: {path}')
    if member.is_dir(): return None
    for i,part in enumerate(path.parts[:-1]):
        room = re.sub(r'(?<=\d)[a-z]$', '', part)
        if room in test_rooms and part not in excluded and (recordings is None or part in recordings):
            return Path(*path.parts[i:]), room
    return None


def crc(path):
    value = 0
    with path.open('rb') as f:
        while chunk := f.read(1024*1024): value=zlib.crc32(chunk,value)
    return value & 0xffffffff


def extract_member(archive, member, target):
    target.parent.mkdir(parents=True,exist_ok=True)
    part = target.with_name(target.name+'.part')
    with archive.open(member) as source, part.open('wb') as dest:
        shutil.copyfileobj(source,dest,length=1024*1024)
    if part.stat().st_size != member.file_size or crc(part) != member.CRC:
        raise IOError(f'CRC/size verification failed: {member.filename}')
    part.replace(target)


def catalog_entry(entry, rooms, recordings=None, excluded=()):
    reader = RangeReader(entry['url'],entry['bytes'],block_size=256*1024)
    inventory = {}
    with zipfile.ZipFile(reader) as archive:
        chosen = []
        for m in archive.infolist():
            selected = selected_path(m, rooms, recordings, excluded)
            if selected: chosen.append((m,*selected))
            path = PurePosixPath(m.filename)
            if len(path.parts)<2: continue
            video = path.parts[-2]
            if not re.fullmatch(r'[a-z_]+_\d{4}[a-z]?',video): continue
            kind = 'rgb' if path.name.startswith('r-') and path.suffix=='.ppm' else 'depth' if path.name.startswith('d-') and path.suffix=='.pgm' else None
            if kind:
                record = inventory.setdefault(video,{'rgb_images':0,'depth_images':0,'compressed_bytes':0,'extracted_bytes':0})
                record[kind+'_images']+=1
                record['compressed_bytes']+=m.compress_size
                record['extracted_bytes']+=m.file_size
        result={'archive':entry['name'],'rooms':sorted({room for _,_,room in chosen}),
                'members':len(chosen),'compressed_bytes':sum(m.compress_size for m,_,_ in chosen),
                'extracted_bytes':sum(m.file_size for m,_,_ in chosen),
                'rgb_images':sum(Path(m.filename).name.startswith('r-') and m.filename.endswith('.ppm') for m,_,_ in chosen),
                'depth_images':sum(Path(m.filename).name.startswith('d-') and m.filename.endswith('.pgm') for m,_,_ in chosen),
                'all_recordings':inventory}
    print(f"{entry['name']}: {len(result['rooms'])} selected rooms, {result['rgb_images']} RGB images",flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    parser.add_argument('--split',type=Path,default=PROJECT/'storage/part3_b/video_split_v2.json')
    parser.add_argument('--archives',type=Path,default=PROJECT/'storage/nyuv2_full_download_manifest.json')
    parser.add_argument('--plan',action='store_true',help='Offline preview; no network or dataset writes')
    parser.add_argument('--catalog-only',action='store_true',help='Read remote ZIP directories and estimate selected download; no video payload')
    parser.add_argument('--verify',action='store_true',help='Recompute CRC for all existing extracted members')
    parser.add_argument('--only-archive',help='Inspect one named archive (diagnostic; not a complete download)')
    parser.add_argument('--training-recordings',nargs='+',help='Download these exact H5 training recordings for raw correspondence checks')
    parser.add_argument('--catalog',type=Path,default=PROJECT/'storage/part3_b/nyu_raw_catalog_v2.json',help='Reuse a previously checked catalog to skip unrelated archives')
    parser.add_argument('--catalog-workers',type=int,default=4)
    parser.add_argument('--range-workers',type=int,default=4,help='HTTP Range concurrency for the default H5 pipeline')
    parser.add_argument('--raw-only',action='store_true',help='Keep extracted raw instead of using the default H5 pipeline')
    args = parser.parse_args()
    if not (args.raw_only or args.training_recordings or args.catalog_only or args.only_archive or args.verify):
        from prepare_nyu_h5_test import main as prepare_h5
        original=sys.argv
        sys.argv=['prepare_nyu_h5_test','--root',str(args.root),'--split',str(args.split),
                  '--catalog',str(args.catalog),'--archives',str(args.archives),
                  '--range-workers',str(args.range_workers)]+(['--plan'] if args.plan else [])
        try:return prepare_h5()
        finally:sys.argv=original
    split = json.loads(args.split.read_text())
    reserved = set(split['groups']['nyuv2']['test'])
    rooms = set(split['nyu_video_test_rooms'])
    if len(reserved)!=215 or not rooms or not rooms <= reserved:
        raise ValueError('Expected pinned official NYU test rooms')
    recordings = set(args.training_recordings) if args.training_recordings else None
    excluded = set() if recordings else set(split.get('nyu_excluded_video_test_recordings',[]))
    if recordings:
        training = set(split['groups']['nyuv2']['train']) | set(split['groups']['nyuv2']['dev'])
        rooms = {re.sub(r'(?<=\d)[a-z]$', '',name) for name in recordings}
        if not rooms <= training:
            raise ValueError('Correspondence checks must use official training-side recordings')
        for name in recordings:
            if not (args.root.expanduser()/'h5/train'/name).is_dir():
                raise ValueError(f'No local H5 training recording {name}')
    entries = json.loads(args.archives.read_text())['archives']
    if args.only_archive:
        entries=[a for a in entries if a['name']==args.only_archive]
        if not entries: parser.error('Unknown archive name')
    if args.catalog and args.catalog.exists():
        catalog=json.loads(args.catalog.read_text())
        if not recordings and catalog.get('split_sha256') != __import__('hashlib').sha256(args.split.read_bytes()).hexdigest():
            raise ValueError('Catalog split identity changed; regenerate --catalog-only first')
        relevant={a['archive'] for a in catalog['archives'] if (recordings & set(a['all_recordings']) if recordings else a['members']>0)}
        if not relevant: raise ValueError('Selected recordings not found in catalog')
        if not args.catalog_only: entries=[e for e in entries if e['name'] in relevant]
    print(f'NYU {"training correspondence" if recordings else "video test"}: {len(rooms)} rooms; target: {args.root}/raw',flush=True)
    print('Read official ZIP directories; download/extract test-room members only. Full Raw archives are not retained.',flush=True)
    if args.plan:
        print(f'Catalog candidates: {len(entries)} official archives. Use --catalog-only for exact selected sizes.')
        print('No training, evaluation, split changes, or dataset downloads performed.')
        return
    root = args.root.expanduser().resolve()
    state = root/('download_state/training_correspondence_v2' if recordings else 'download_state/test_raw_v2')
    if args.catalog_only:
        summaries=[]
        with ThreadPoolExecutor(max_workers=args.catalog_workers) as pool:
            jobs=[pool.submit(catalog_entry,e,rooms,recordings,excluded) for e in entries]
            for job in as_completed(jobs):
                summaries.append(job.result())
                write_json(state/'catalog_progress.json',{'archives':summaries})
        coverage=set().union(*(set(s['rooms']) for s in summaries))
        report={'status':'catalog_only','split_sha256':__import__('hashlib').sha256(args.split.read_bytes()).hexdigest(),
                'rooms':sorted(coverage),'missing_rooms':sorted(rooms-coverage),'archives':sorted(summaries,key=lambda x:x['archive']),
                **{k:sum(s[k] for s in summaries) for k in ('rgb_images','depth_images','extracted_bytes')},
                'compressed_member_bytes':sum(s['compressed_bytes'] for s in summaries)}
        write_json(state/'catalog.json',report)
        if report['missing_rooms'] and not args.only_archive: raise RuntimeError(f'Missing rooms: {report["missing_rooms"]}')
        print(json.dumps({k:v for k,v in report.items() if k not in ('archives','rooms')},indent=2),flush=True)
        return
    coverage, summaries = set(), []
    for entry in entries:
        name = entry['name']
        # Reuse complete official ZIPs if already present on either shared volume.
        possible = [root/'archives/raw'/name,
                    Path.home()/'Documents/ResourcesLow/Datasets/nyu_depth_v2/archives/raw'/name]
        local = next((p for p in possible if p.is_file() and p.stat().st_size==entry['bytes']),None)
        reader = None if local else RangeReader(entry['url'],entry['bytes'],block_size=256*1024)
        source = local if local else reader
        with zipfile.ZipFile(source) as archive:
            chosen=[]
            for member in archive.infolist():
                selection=selected_path(member,rooms,recordings,excluded)
                if selection: chosen.append((member,*selection))
            covered={room for _,_,room in chosen};coverage.update(covered)
            summary={'archive':name,'rooms':sorted(covered),'members':len(chosen),
                     'rgb_images':sum(Path(m.filename).name.startswith('r-') and m.filename.endswith('.ppm') for m,_,_ in chosen),
                     'depth_images':sum(Path(m.filename).name.startswith('d-') and m.filename.endswith('.pgm') for m,_,_ in chosen),
                     'compressed_bytes':sum(m.compress_size for m,_,_ in chosen),
                     'extracted_bytes':sum(m.file_size for m,_,_ in chosen)}
            summaries.append(summary)
            print(f'{name}: {len(covered)} test rooms, {len(chosen)} files, {summary["compressed_bytes"]/1e9:.2f} GB compressed',flush=True)
            if args.catalog_only: continue
            if reader:
                reader.block_size=4*1024*1024;reader.cache.clear()
            checkpoint = state/(name+'.json')
            completed=json.loads(checkpoint.read_text()).get('completed',{}) if checkpoint.exists() else {}
            # Store one checksum per completed output, so partial runs resume safely.
            for i,(member,relative,room) in enumerate(chosen):
                target=root/'raw'/relative
                if not target.resolve().is_relative_to((root/'raw').resolve()):
                    raise ValueError(f'Extraction target escapes raw root: {target}')
                key=str(relative)
                record={'crc32':member.CRC,'bytes':member.file_size}
                reusable=(target.is_file() and target.stat().st_size==member.file_size
                          and (completed.get(key)==record or crc(target)==member.CRC))
                if reusable and args.verify: reusable=crc(target)==member.CRC
                if not reusable: extract_member(archive,member,target)
                completed[key]=record
                if (i+1)%200==0:
                    write_json(checkpoint,{'archive':name,'url':entry['url'],'completed':completed})
                    print(f'  {i+1}/{len(chosen)} members verified/extracted',flush=True)
            write_json(checkpoint,{'archive':name,'url':entry['url'],'completed':completed,'status':'complete'})
    report={'split_sha256':__import__('hashlib').sha256(args.split.read_bytes()).hexdigest(),
            'rooms':sorted(coverage),'missing_rooms':sorted(rooms-coverage),'archives':summaries,
            'compressed_member_bytes':sum(x['compressed_bytes'] for x in summaries),
            'extracted_bytes':sum(x['extracted_bytes'] for x in summaries),
            'rgb_images':sum(x['rgb_images'] for x in summaries),
            'depth_images':sum(x['depth_images'] for x in summaries),
            'validation':'Each selected ZIP member checked using official ZIP CRC32 and size; full-package MD5 not applicable to range downloads',
            'status':'catalog_only' if args.catalog_only else 'downloaded_and_crc_verified',
            'preprocessing':'Raw RGB/infrared depth still require timestamp synchronization and toolbox projection before video depth scoring'}
    write_json(state/('catalog.json' if args.catalog_only else 'complete.json'),report)
    if rooms-coverage and not args.only_archive:
        raise RuntimeError(f'Test rooms missing from official archives: {sorted(rooms-coverage)}')
    print(json.dumps({k:v for k,v in report.items() if k not in ('rooms','archives')},indent=2),flush=True)


if __name__=='__main__': main()
