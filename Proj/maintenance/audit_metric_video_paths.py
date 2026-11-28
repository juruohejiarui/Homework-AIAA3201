"""Check every referenced RGB/GT file in the shared metric manifest without decoding images."""
import json
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[1]
ROOT=PROJECT/'outputs/part3_b_video_v2'


def main():
    manifest=json.loads((ROOT/'data.json').read_text())
    paths={}
    for row in manifest['samples']:
        for field in ('previous_rgb','current_rgb','gt','previous_gt'):
            if row.get(field):
                paths.setdefault(row[field],set()).add(row['dataset'])
    for row in manifest.get('static_test_anchors',[]):
        for field in ('rgb','gt'):
            if row.get(field): paths.setdefault(row[field],set()).add('nyuv2')
    missing=[]
    counts={ds:0 for ds in ('tum','nyuv2')}
    for n,(value,datasets) in enumerate(sorted(paths.items()),1):
        for ds in datasets:
            counts[ds]+=1
        if not Path(value).is_file():
            missing.append({'path':value,'datasets':sorted(datasets)})
        if n%25000==0:
            print(f'Files checked {n}/{len(paths)}',flush=True)
    result={'manifest':str(ROOT/'data.json'),'unique_files':len(paths),'files_by_dataset':counts,
            'missing_count':len(missing),'missing':missing,
            'scope':'Every referenced RGB/GT path; file existence, not full decoding or content checksums'}
    (ROOT/'file_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='missing'},indent=2),flush=True)
    if missing:
        raise SystemExit(1)


if __name__=='__main__':
    main()
