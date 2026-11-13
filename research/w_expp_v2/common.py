"""Exclusive artifact writing, fresh matched data and provenance."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from ris_blind_sync import SimulationConfig,generate_synthetic_case

ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'research/w_expp_v2'
OUT=Path(os.environ.get('W_EXPP_V2_OUTPUT',str(ROOT/'results/w_expp_v2'))).resolve()
P=json.loads((HERE/'protocol.json').read_text())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()


def write_json(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False)


def provenance():
    import platform
    cpu=next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name'))
    return dict(git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),
                cpu=cpu,numerical_threads=1,device='CPU',protocol_sha256=sha(HERE/'protocol.json'))


def generate(split):
    if split=='test':
        assert (OUT/'validation_lock.json').exists(),'Commit the validation lock before generating fresh tests'
    start=P[f'{split}_seed_start'];n=P[f'{split}_samples_per_snr'];cases=[]
    for snr in P['snrs']:
        for seed in range(start,start+n):
            c=generate_synthetic_case(SimulationConfig(snr_db=snr,seed=seed))
            identity=hashlib.sha256(c['y'].tobytes()+c['x'].tobytes()+c['m_true'].tobytes()).hexdigest()
            cases.append(dict(snr=snr,seed=seed,k_true=c['n_delay_true_1based']-1,
                y=c['y'],x=c['x'],truth=c['m_true'],sample_sha256=identity))
    return cases


def data(split):
    archive=OUT/f'{split}_inputs.npz';meta=OUT/f'{split}_inputs.json'
    if not archive.exists():
        cases=generate(split)
        with archive.open('xb') as f:np.savez_compressed(f,y=np.stack([c['y'] for c in cases]),
            x=np.stack([c['x'] for c in cases]),truth=np.stack([c['truth'] for c in cases]))
        write_json(meta,[{k:c[k] for k in ['snr','seed','k_true','sample_sha256']} for c in cases])
    rows=json.loads(meta.read_text())
    with np.load(archive) as a:arrays={k:a[k] for k in ['y','x','truth']}
    return [r|{k:arrays[k][i] for k in arrays} for i,r in enumerate(rows)]


def identity(case):return {k:case[k] for k in ['snr','seed','k_true','sample_sha256']}
