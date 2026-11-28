"""Restore the pinned Apple reference source and checkpoint; never modify the conda environment."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

PROJECT = Path(__file__).resolve().parents[1]
REVISION = '9e65e4dbe9568d23c546fcec53302b10445e109e'
URL = 'https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt'
SHA256 = '3eb35ca68168ad3d14cb150f8947a4edf85589941661fdb2686259c80685c0ce'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    source=PROJECT/'third_party/ml-depth-pro'
    weights=PROJECT/'checkpoints/depth_pro.pt'
    if not source.exists() and not args.check:
        subprocess.run(['git','clone','https://github.com/apple-aiml-research/ml-depth-pro',str(source)],check=True)
        subprocess.run(['git','-C',str(source),'checkout',REVISION],check=True)
    if not (source/'src/depth_pro/depth_pro.py').is_file():
        raise FileNotFoundError(source)
    revision=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    if revision!=REVISION:
        raise ValueError(f'Depth Pro source revision differs: {revision}; preserve it and inspect before restoring')
    if not weights.exists() and not args.check:
        weights.parent.mkdir(exist_ok=True)
        partial=weights.with_suffix('.pt.part')
        subprocess.run(['curl','-L','--fail','--retry','3','-C','-','-o',str(partial),URL],check=True)
        with partial.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=SHA256:
                raise ValueError('Checkpoint hash mismatch; partial download retained')
        partial.replace(weights)
    with weights.open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    if digest!=SHA256:
        raise ValueError('Existing checkpoint differs; it has not been overwritten')
    record={'url':URL,'sha256':digest,'bytes':weights.stat().st_size,'upstream_revision':revision,
            'checksum_origin':'SHA256 of the Apple official download verified locally on 2026-11-17',
            'precision':'float32','input':'RGB only; estimated focal length'}
    if not args.check:
        weights.with_suffix('.source.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    main()
