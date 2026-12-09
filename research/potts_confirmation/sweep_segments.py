"""Samples-per-segment sweep: vary dwell time (D samples at fs=4B) and sampling rate
(fs in {2B,4B,8B} at fixed physical dwell 0.5us). Receiver frozen, no dwell/rate input.
Fresh seeds 3,200,000+. Methods: EXPP baseline vs proposed adaptive.
"""
import os, sys, json, time
os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src')); sys.path.insert(0,str(ROOT/'sandbox'/'dev'))
from common import case, best_phase_acc, solve_joint, TAES_FINAL_PRESET
from adaptive import rx, gen_fs
OUT=ROOT/'results'/'potts_confirmation'; SEED0=3_200_000; SNRS=[-4,-2,0]

def worker(t):
    if t['mode']=='dwell':
        c=case(t['seed'],t['snr'],True,t['fmod']); y,x,k0,mt=c['y'],c['x'],c['k0'],c['m_true']; D=t['D']; fs=4
    else:
        c=gen_fs(t['seed'],t['snr'],fs_factor=t['fsfac'],hold_us=0.5,random_phase=True)
        y,x,k0,mt=c['y'],c['x'],c['k0'],c['m_true']; D=round(0.5e-6*t['fsfac']*10e6); fs=t['fsfac']
    rows=[]
    for name in ['expp','prop']:
        t0=time.perf_counter()
        if name=='expp':
            r=solve_joint(y,x,**TAES_FINAL_PRESET); k,m=r['k_est'],r['m_est_hard']
        else:
            k,m=rx(y,x,adaptive=True)
        dt=time.perf_counter()-t0
        rows.append(dict(mode=t['mode'],D=D,fs=fs,snr=t['snr'],seed=t['seed'],method=name,
                         hit=bool(k==k0),mae=int(abs(k-k0)),acc=best_phase_acc(m,mt)[0],time_ms=dt*1e3))
    return rows

def tasks():
    T=[]
    for D,fmod in [(8,2.5e6),(10,2e6),(16,1.25e6),(20,1e6),(32,0.625e6),(40,0.5e6),(64,0.3125e6)]:
        for snr in SNRS:
            for s in range(100):
                T.append(dict(mode='dwell',D=D,fmod=fmod,snr=snr,seed=SEED0+s))
    for fsfac in [2,4,8]:
        for snr in SNRS:
            for s in range(100):
                T.append(dict(mode='fs',fsfac=fsfac,snr=snr,seed=SEED0+s))
    return T

if __name__=='__main__':
    T=tasks(); print('sweep tasks:',len(T),flush=True); rows=[]; t0=time.perf_counter()
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i,rr in enumerate(ex.map(worker,T,chunksize=4)):
            rows.extend(rr)
            if (i+1)%500==0: print(f'{i+1}/{len(T)} {time.perf_counter()-t0:.0f}s',flush=True)
    json.dump(rows,open(OUT/'segment_sweep.json','w'))
    import collections
    g=collections.defaultdict(list)
    for r in rows: g[(r['mode'],r['D'],r['fs'],r['snr'],r['method'])].append(r)
    print('==== dwell sweep (fs=4B) ====')
    for D in [8,10,16,20,32,40,64]:
        for snr in SNRS:
            e=g[('dwell',D,4,snr,'expp')]; p=g[('dwell',D,4,snr,'prop')]
            print(f'D{D:2d} snr{snr:+d}: EXPP hit{100*np.mean([r["hit"] for r in e]):5.1f}/acc{np.mean([r["acc"] for r in e]):5.1f}  PROP hit{100*np.mean([r["hit"] for r in p]):5.1f}/acc{np.mean([r["acc"] for r in p]):5.1f}')
    print('==== fs sweep (physical dwell 0.5us) ====')
    for fs in [2,4,8]:
        D=round(0.5e-6*fs*10e6)
        for snr in SNRS:
            e=g[('fs',D,fs,snr,'expp')]; p=g[('fs',D,fs,snr,'prop')]
            print(f'fs{fs}B D{D:2d} snr{snr:+d}: EXPP hit{100*np.mean([r["hit"] for r in e]):5.1f}/acc{np.mean([r["acc"] for r in e]):5.1f}  PROP hit{100*np.mean([r["hit"] for r in p]):5.1f}/acc{np.mean([r["acc"] for r in p]):5.1f}')
    print('DONE sweep',flush=True)
