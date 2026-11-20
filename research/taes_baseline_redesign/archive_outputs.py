"""Lossless post-execution storage only; never changes inference or statistics.

Raw originals stay local. Each tar.xz contains exact original JSON/NPZ bytes;
every member is checksum-verified before the archive manifest is written.
"""
import argparse,hashlib,json,tarfile,sys
from pathlib import Path
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


@contextmanager
def open_independent_result(folder, filename):
    """Read an independent run from its unpacked file or its per-record archive."""
    folder = Path(folder)
    raw = folder / "independent" / filename
    if raw.is_file():
        with raw.open("rb") as stream:
            yield stream
        return

    packed = folder / "independent_archive" / f"{raw.stem}.tar.xz"
    member = f"independent/{raw.name}"
    with tarfile.open(packed, "r:xz") as archive:
        with archive.extractfile(member) as stream:
            yield stream


def pack(job):
    folder,stem=job;folder=Path(folder);target=folder/'independent_archive'/f'{stem}.tar.xz'
    members=[]
    for ext in ['json','npz']:
        p=folder/'independent'/f'{stem}.{ext}';members.append(dict(path=str(p.relative_to(folder)),sha256=digest(p),bytes=p.stat().st_size))
    with tarfile.open(target,'x:xz',preset=6) as archive:
        for m in members:archive.add(folder/m['path'],arcname=m['path'],recursive=False)
    with tarfile.open(target,'r:xz') as archive:
        for m in members:
            h=hashlib.sha256();f=archive.extractfile(m['path'])
            for b in iter(lambda:f.read(1048576),b''):h.update(b)
            assert h.hexdigest()==m['sha256']
    return dict(archive=str(target.relative_to(folder)),sha256=digest(target),bytes=target.stat().st_size,members=members)


def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',required=True);p.add_argument('--workers',type=int,default=8);a=p.parse_args();folder=Path(a.folder)
    done=json.loads((folder/'independent_completion.json').read_text());assert done['completed']==done['expected']==2400
    stems=sorted(p.stem for p in (folder/'independent').glob('*.json'));assert len(stems)==2400
    (folder/'independent_archive').mkdir(exist_ok=False)
    records=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(pack,[(str(folder),s) for s in stems],chunksize=1):
            records.append(r)
            if len(records)%100==0:print('lossless archives',len(records),'/',len(stems),flush=True)
    with (folder/'independent_archive_manifest.json').open('x') as f:json.dump(dict(records=records,raw_files_deleted=False,compression='Python tarfile xz preset6',python=sys.version),f,indent=2)
    with (folder/'.gitignore').open('x') as f:f.write('/independent/\n/validation_postlock_audit/\n')


if __name__=='__main__':main()
