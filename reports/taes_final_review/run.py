"""Fresh-seed, matched-condition final review experiments; exclusive writes."""
import argparse,hashlib,json,gzip,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
from ris_blind_sync import SimulationConfig,generate_synthetic_case
from ris_blind_sync.solver.candidate_search import solve_joint
from .engine import solve,demod,accuracy

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;OUT=ROOT/'results/taes_final_review'
P=json.loads((HERE/'EXPERIMENT_PROTOCOL.json').read_text())

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
def case(snr,seed,phase):
    c=generate_synthetic_case(SimulationConfig(seed=seed,snr_db=snr));y,x,t=c['y'],c['x'],c['m_true'];k=c['n_delay_true_1based']-1
    phi=float(np.random.default_rng(np.random.SeedSequence([seed,271828])).uniform(-np.pi,np.pi)) if phase=='uniform_phase' else 0.
    clean=np.zeros_like(y);clean[k:k+len(x)]=10**(snr/20)*x*t
    y=y+(np.exp(1j*phi)-1)*clean
    return dict(y=y,x=x,truth=t,k_true=k,snr=snr,seed=seed,phase=phase,phi=phi,
        sample_sha256=hashlib.sha256(y.tobytes()+x.tobytes()+t.tobytes()).hexdigest())

def oracle_one(c):
    common={k:c[k] for k in ['k_true','snr','seed','phase','phi','sample_sha256']};results={};vectors={}
    for structure in P['modulations']:
        tick=perf_counter();m,g=demod(c['y'][c['k_true']:c['k_true']+len(c['x'])],c['x'],structure)
        name='oracle_'+structure;results[name]=common|dict(k_est=c['k_true'],accuracy=accuracy(m,c['truth']),runtime=perf_counter()-tick);vectors[name]=m
    return results,vectors

def one(c):
    common={k:c[k] for k in ['k_true','snr','seed','phase','phi','sample_sha256']};results={};vectors={};histories={}
    for structure in P['modulations']:
        for delay in P['delay_methods']:
            for score in P['scores']:
                name=structure+'__'+delay+'__'+score;r=solve(c['y'],c['x'],delay,score,structure)
                if name=='samplewise__native_expp__raw':
                    ref=solve_joint(c['y'],c['x']);assert ref['k_est']==r['k'];np.testing.assert_array_equal(ref['m_est_cont'],r['m'])
                for h in r['history']:
                    true=c['k_true'];ranked=h['ranked'];fits=h['fits']
                    h.update(true_in_gate=h['gate_min']<=true<=h['gate_max'],true_in_local=true in h['pool'],
                        recall_top1=true in ranked[:1],recall_top4=true in ranked[:4],recall_top8=true in ranked[:8],
                        selected_hit=h['selected']==true,
                        shadow_winners={s:max(fits,key=lambda f:f['scores'][s])['k'] for s in P['scores']})
                results[name]=common|dict(k_est=r['k'],accuracy=accuracy(r['m'],c['truth']),runtime=r['runtime'],coarse=r['coarse'])
                vectors[name]=r['m'];histories[name]=r['history']
    return results,vectors,histories

def point(rows):
    e=np.array([abs(r['k_est']-r['k_true']) for r in rows]);a=np.array([r['accuracy'] for r in rows]);hit=e==0
    return dict(n=len(rows),delay_mae=float(e.mean()),hit=float(100*hit.mean()),accuracy=float(a.mean()),conditional=float(a[hit].mean()) if hit.any() else None,runtime=float(np.mean([r['runtime'] for r in rows])))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('split',choices=['validation','test']);args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.split=='test':assert (OUT/'validation_lock.json').exists()
    folder=OUT/args.split;folder.mkdir(exist_ok=False)
    lo,hi=P[args.split+'_seeds'];start=perf_counter();summaries={}
    for phase in P['phase_conditions']:
        records={};vectors={};cases=[case(s,seed,phase) for s in P['snrs'] for seed in range(lo,hi+1)]
        with (folder/f'{phase}.inputs.npz').open('xb') as f:np.savez_compressed(f,y=np.stack([c['y'] for c in cases]),x=np.stack([c['x'] for c in cases]),truth=np.stack([c['truth'] for c in cases]))
        with (folder/f'{phase}.oracle.jsonl').open('x') as oracle_file,ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn')) as oracle_pool:
            for rs,vs in oracle_pool.map(oracle_one,cases,chunksize=1):
                for name,r in rs.items():records.setdefault(name,[]).append(r);vectors.setdefault(name,[]).append(vs[name]);oracle_file.write(json.dumps(dict(method=name,**r))+'\n')
        write(folder/f'{phase}.oracle_summary.json',{n:point(r) for n,r in records.items()})
        print('Oracle complete before full blind:',args.split,phase,flush=True)
        with (folder/f'{phase}.records.jsonl').open('x') as fp,gzip.open(folder/f'{phase}.trajectories.jsonl.gz','xt') as ft:
            with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn')) as pool:
                for i,(rs,vs,hs) in enumerate(pool.map(one,cases,chunksize=1)):
                    for name,r in rs.items():records.setdefault(name,[]).append(r);vectors.setdefault(name,[]).append(vs[name]);fp.write(json.dumps(dict(method=name,**r))+'\n')
                    for name,h in hs.items():ft.write(json.dumps(dict(method=name,snr=cases[i]['snr'],seed=cases[i]['seed'],history=h))+'\n')
                    if (i+1)%50==0:print(args.split,phase,i+1,'/',len(cases),flush=True)
        for name,m in vectors.items():
            with (folder/f'{phase}__{name}.npz').open('xb') as f:np.savez_compressed(f,m_cont=np.stack(m))
        summaries[phase]={'pooled':{n:point(r) for n,r in records.items()},'per_snr':{str(s):{n:point([v for v in r if v['snr']==s]) for n,r in records.items()} for s in P['snrs']}}
    write(folder/'summary.json',dict(conditions=summaries,protocol_sha256=sha(HERE/'EXPERIMENT_PROTOCOL.json'),elapsed_seconds=perf_counter()-start))
    if args.split=='validation':
        pooled=summaries['positive_real']['pooled'];eligible=[]
        for score in P['scores']:
            old='samplewise__native_expp__'+score;new='samplewise__direct_argmax__'+score;a,b=pooled[old],pooled[new]
            eligible.append(new if b['accuracy']>=a['accuracy'] and b['hit']>=a['hit'] and b['delay_mae']<=a['delay_mae'] else old)
        chosen=min(eligible,key=lambda n:(-pooled[n]['accuracy'],-pooled[n]['hit'],pooled[n]['delay_mae'],P['scores'].index(n.split('__')[-1])))
        write(OUT/'validation_selection.json',dict(selected=chosen,validation_sha256=sha(folder/'summary.json'),protocol_sha256=sha(HERE/'EXPERIMENT_PROTOCOL.json')))
        print('validation selected',chosen,flush=True)

if __name__=='__main__':main()
