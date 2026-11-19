"""Campaign identities, observed-seed audit, paired generation, checkpoint gate."""
import hashlib,json,re,os,platform,subprocess
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).parent
SNRS=[-4,-2,0,2,4,6]


def candidate_window(y,x):
    from ris_blind_sync.solver.core import build_sliding_matrix,stci_coarse,m_sign_init,gated_correlation_argmax
    Y=build_sliding_matrix(y,len(x));coarse=stci_coarse(Y,x);m=m_sign_init(Y[:,coarse],x)
    _,raw=gated_correlation_argmax(Y,x,m,coarse,len(x)//2)
    pool=np.arange(max(0,raw-8),min(Y.shape[1],raw+9))
    return int(pool[np.argmax(abs(Y[:,pool].conj().T@(x*m))**2)])


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,data):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    with Path(p).open('x') as f:json.dump(data,f,indent=2,allow_nan=False)


def case(snr,seed,phase):
    from ris_blind_sync import SimulationConfig,generate_synthetic_case
    c=generate_synthetic_case(SimulationConfig(seed=seed,snr_db=snr))
    y,x,t=c['y'],c['x'],c['m_true'];k=c['n_delay_true_1based']-1
    phi=float(np.random.default_rng(np.random.SeedSequence([seed,271828])).uniform(-np.pi,np.pi)) if phase=='uniform_phase' else 0.
    clean=np.zeros_like(y);clean[k:k+len(x)]=10**(snr/20)*x*t
    changed=y+(np.exp(1j*phi)-1)*clean
    return dict(y=changed,x=x,truth=t,k_true=k,seed=seed,snr=snr,phase=phase,phi=phi,
                sample_sha256=hashlib.sha256(changed.tobytes()+x.tobytes()+t.tobytes()).hexdigest())


def audit_history():
    used=set();intervals=[];files=[]
    allowed={'.json','.jsonl','.md','.txt','.log','.py','.m'}
    for base in ['research','reports','results','docs','src','tests']:
        for p in (ROOT/base).rglob('*'):
            if p.suffix not in allowed or not p.is_file() or '__pycache__' in p.parts:continue
            text=p.read_text(errors='replace');files.append({'path':str(p.relative_to(ROOT)),'sha256':sha(p)})
            used.update(int(s) for s in re.findall(r'(?<![A-Za-z0-9_.])\d{1,10}(?![A-Za-z0-9_.])',text))
            for a,b in re.findall(r'(?<!\d)(\d{3,10})\s*(?:\.\.|--|–|—|-)\s*(\d{3,10})(?!\d)',text):
                a,b=int(a),int(b)
                if a<=b:intervals.append((a,b))
    start=1000000
    while any(s in used or any(a<=s<=b for a,b in intervals) for s in range(start,start+200)):start+=1000
    return dict(scope='conservative all-integer-token and explicit-range audit; no historical performance used for parameter selection',
                files=files,integer_token_count=len(used),intervals=intervals,test_seeds=list(range(start,start+200)))


def checkpoint_gate():
    items=[];splits=[]
    for family in ['positive_real','uniform_phase']:
        dataset=ROOT/f'results/taes_final_review/cnn_datasets/{family}.npz'
        with np.load(dataset) as z:
            tr=z['train_ids'];va=z['val_ids'];assert not set(tr)&set(va) and len(tr)==2040 and len(va)==360
        for seed in range(3):
            folder=ROOT/f'results/taes_final_review/cnn_training/{family}_init{seed}'
            s=json.loads((folder/'summary.json').read_text());checkpoint=folder/'checkpoint.pth'
            assert sha(checkpoint)==s['checkpoint_sha256'] and sha(dataset)==s['dataset_sha256']
            assert s['train_record_ids']==tr.tolist() and s['validation_record_ids']==va.tolist()
            splits.append((s['train_record_ids'],s['validation_record_ids']))
            items.append(dict(family=family,training_seed=seed,path=str(checkpoint.relative_to(ROOT)),sha256=sha(checkpoint),summary_sha256=sha(folder/'summary.json'),training=s))
    assert all(s==splits[0] for s in splits)
    return items


def code_identity():
    files=list((ROOT/'src').rglob('*.py'))+list(HERE.rglob('*.py'))
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(files) if '__pycache__' not in p.parts}


def verify_code(lock):
    for p,h in lock['code_hashes'].items():
        if sha(ROOT/p)!=h:raise RuntimeError('Frozen code drift: '+p)


def environment():
    import scipy,numba,torch
    from threadpoolctl import threadpool_info
    return dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,numba=numba.__version__,torch=torch.__version__,
        CPU=next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),
        affinity=sorted(os.sched_getaffinity(0)),threads=threadpool_info(),optional_ipopt='unavailable',
        timing='single-thread pinned workers; JIT/import warmup excluded and separately timed; initialization included')
