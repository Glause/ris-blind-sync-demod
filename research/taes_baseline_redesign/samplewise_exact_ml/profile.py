"""Serial, finite, validation-only profiling. Does not import historical runners."""
import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
import platform
import importlib.metadata
from pathlib import Path
import resource
import subprocess
import sys
import threading
import time
import numpy as np
from .solver import full_window, phase_sweep

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).parent
REPORT=ROOT/'reports/taes_exact_ml_diagnostic'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False)


def protocol():return json.loads((HERE/'profiling_protocol.json').read_text())


def prepare():
    plan=protocol();gate=json.loads((ROOT/plan['stage_a_gate']).read_text());assert gate['status']=='PASS'
    target=REPORT/'stage_b';target.mkdir(exist_ok=False);(target/'inputs').mkdir()
    from ris_blind_sync import SimulationConfig,generate_synthetic_case
    historical=ROOT/'results/taes_final_review/validation';metadata={};manifests=[]
    for phase in plan['physical_phase_conditions']:
        selected={}
        with (historical/f'{phase}.records.jsonl').open() as f:
            for line in f:
                r=json.loads(line)
                if r['method']=='samplewise__direct_argmax__regularized' and r['snr']==0 and r['seed'] in plan['validation_seeds']:
                    selected[r['seed']]=r
        assert set(selected)==set(plan['validation_seeds'])
        with np.load(historical/f'{phase}.inputs.npz') as z:
            for seed in plan['validation_seeds']:
                row=100+seed-120000
                y,x,t=z['y'][row].copy(),z['x'][row].copy(),z['truth'][row].copy()
                sample_sha=hashlib.sha256(y.tobytes()+x.tobytes()+t.tobytes()).hexdigest()
                assert sample_sha==selected[seed]['sample_sha256']
                metadata[(320,phase,seed)]=dict(y=y,x=x,truth=t,k_true=selected[seed]['k_true'],phi=selected[seed]['phi'],
                    provenance=dict(source=str((historical/f'{phase}.inputs.npz').relative_to(ROOT)),source_sha256=sha(historical/f'{phase}.inputs.npz'),row=row,
                                    record_metadata=str((historical/f'{phase}.records.jsonl').relative_to(ROOT)),record_file_sha256=sha(historical/f'{phase}.records.jsonl'),sample_sha256=sample_sha,kind='existing validation'))
    for seed in plan['validation_seeds']:
        cfg=SimulationConfig(seed=seed,snr_db=0,bandwidth=5e6);r=generate_synthetic_case(cfg)
        assert r['M']==160 and len(r['y'])==1600
        y,x,t,k=r['y'],r['x'],r['m_true'],r['n_delay_true_1based']-1
        clean=np.zeros_like(y);clean[k:k+len(x)]=x*t
        for phase in plan['physical_phase_conditions']:
            phi=0. if phase=='positive_real' else float(np.random.default_rng(np.random.SeedSequence([seed,271828])).uniform(-np.pi,np.pi))
            changed=y+(np.exp(1j*phi)-1)*clean
            np.testing.assert_allclose(changed-np.exp(1j*phi)*clean,y-clean,atol=2e-15,rtol=0)
            metadata[(160,phase,seed)]=dict(y=changed,x=x,truth=t,k_true=k,phi=phi,
                provenance=dict(kind='validation configuration variant via unchanged public generator',config=asdict(cfg),simulator_sha256=sha(ROOT/'src/ris_blind_sync/simulation.py')))
    for (m,phase,seed),case in sorted(metadata.items()):
        tag=f'M{m}_{phase}_{seed}';path=target/'inputs'/f'{tag}.npz'
        with path.open('xb') as f:np.savez_compressed(f,**{k:v for k,v in case.items() if k!='provenance'})
        manifests.append(dict(tag=tag,M=m,N=len(case['y']),L=len(case['y'])-m+1,seed=seed,phase=phase,snr_db=0,
                              input_sha256=sha(path),phi=case['phi'],provenance=case['provenance']))
    write(target/'input_manifest.json',dict(records=manifests,protocol=plan,protocol_sha256=sha(HERE/'profiling_protocol.json'),
        generator_not_modified=True,formal_test_access=False,
        history='Historical validation range120000..120049 used by prior score/phase selection; these are not untouched confirmation data. Current campaign GA tuning used120000 and post-lock audit120001..120009.',
        excluded_formal_test_ranges=[[9999,10198],[130000,130199],[1001000,1001199]],
        new_formal_test_seeds=None))
    write(target/'source_lock.json',{str(p.relative_to(ROOT)):sha(p) for p in list(HERE.rglob('*.py'))+[
        HERE/'profiling_protocol.json',ROOT/'src/ris_blind_sync/solver/core.py',ROOT/'src/ris_blind_sync/solver/candidate_search.py',
        ROOT/'src/ris_blind_sync/simulation.py',ROOT/'src/ris_blind_sync/config.py',ROOT/'research/taes_baseline_redesign/campaign_fast.py']})
    write(target/'environment.json',dict(python=platform.python_version(),
        versions={p:importlib.metadata.version(p) for p in ['numpy','scipy','numba','llvmlite']},
        CPU=next(line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),
        threads={p:os.environ.get(p) for p in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']},
        startup_policy='Fresh interpreter per run; module import before worker and setup/algebra warmup excluded from inference timer. Setup/warmup recorded; native library and allocator differences disclosed.'))
    print('Prepared 8 validation observations, audited M320 originals and natural M160 configuration',flush=True)


def rss():
    return int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')


def worker(tag,method,repeat,cpu):
    process_start=time.perf_counter();os.sched_setaffinity(0,{cpu})
    target=REPORT/'stage_b'
    with np.load(target/'inputs'/f'{tag}.npz') as z:y=z['y'];x=z['x'];truth=z['truth'];k0=int(z['k_true'])
    if method=='Proposed':
        from ris_blind_sync.solver.candidate_search import solve_joint,TAES_FINAL_PRESET
    if method=='Full-delay EXPP-I':
        from research.taes_baseline_redesign.campaign_fast import full_scan
        # Independent tiny algebra warmup for cached JIT gain/cost helpers, not a data-derived initialization.
        full_scan(np.arange(10,dtype=complex),np.ones(3),method='expp',order_mode='ascending')
    setup=time.perf_counter()-process_start;gc.collect()
    from threadpoolctl import threadpool_info
    threads=threadpool_info()
    assert all(v['num_threads']==1 for v in threads),'Set all numerical libraries to one thread'
    baseline=rss();peak=[baseline];stop=threading.Event()
    def monitor():
        while not stop.wait(.001):peak[0]=max(peak[0],rss())
    thread=threading.Thread(target=monitor,daemon=True);t=time.perf_counter();thread.start()
    try:
        if method.startswith('Exact'):
            r=full_window(y,x,'complex' if method=='Exact complex' else 'positive')
            k,m,g=r['k'],r['hard'],r['gain'];timing={v:r[v] for v in ['correlation_seconds','inner_solve_seconds','total_seconds']}
            work={v:r[v] for v in ['visited_delays','legal_delays','coverage','phase_sweep_calls','closed_form_calls']}
            arrays={v:r[v] for v in ['scores','gains','all_hard_indices','interval_counts','window_seconds']}
        elif method=='Proposed':
            r=solve_joint(y,x,**TAES_FINAL_PRESET,trace=True,profile=True)
            k,m=r['k_est'],r['m_est_hard'];g=np.vdot(x*m,y[k:k+len(x)])/np.vdot(x,x).real
            timing=r['timings_seconds'];work=dict(candidate_fits=sum(len(a['selected']) for a in r['trace']['iterations']),coverage=None)
            arrays=dict(hard=m,continuous=r['m_est_cont']);work['gradients']=120*work['candidate_fits']
        else:
            r=full_scan(y,x,method='expp',order_mode='stci');k,m,g=int(r['k']),r['hard'],r['gain']
            assert r['complete_scan'] and r['visited']==len(y)-len(x)+1
            timing=dict(total_seconds=r['seconds']);work=r['work']|dict(coverage=r['coverage'],visited_delays=r['visited'])
            arrays=dict(window_objectives=r['window_objectives'],all_hard_indices=r['window_hard'],trajectory=r['trajectory'])
    finally:
        elapsed=time.perf_counter()-t;peak[0]=max(peak[0],rss());stop.set();thread.join()
    residual=y.copy();residual[k:k+len(x)]-=g*x*m
    data_rss=float(np.vdot(residual,residual).real);variation=float(np.sum(abs(np.diff(m))**2))
    meta=dict(tag=tag,method=method,repeat=repeat,M=len(x),N=len(y),delay=k,true_delay=k0,gain=[float(complex(g).real),float(complex(g).imag)],
        seconds=elapsed,timing=timing,work=work,complete_scan=(work.get('coverage')==1 if method!='Proposed' else None),
        data_residual_squared=data_rss,alpha6_hard_refit_objective=.5*data_rss+3*variation,variation_squared=variation,
        comparison_scope='Exact alpha0; Proposed/Full-delay EXPP alpha6, not same-target solver comparison',
        starting_RSS_bytes=baseline,sampled_peak_RSS_bytes=peak[0],sampled_increment_bytes=max(0,peak[0]-baseline),
        process_high_water_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,memory_sampling_seconds=.001,
        cpu_affinity=list(os.sched_getaffinity(0)),worker_setup_and_independent_warmup_seconds=setup,
        numerical_libraries=threads,
        interpreter_imports_before_worker_entry_not_timed=True,status='completed')
    if method=='Exact complex':meta['selected_window_phase_trace']=phase_sweep(np.conj(x)*y[k:k+len(x)],float(np.vdot(x,x).real),trace=True).trace
    out=target/'runs';out.mkdir(exist_ok=True);name=f'{tag}__{method.replace(" ","_")}__r{repeat}'
    with (out/f'{name}.npz').open('xb') as f:np.savez_compressed(f,hard=m,**{k:v for k,v in arrays.items() if k!='hard'})
    write(out/f'{name}.json',meta)


def run():
    plan=protocol();target=REPORT/'stage_b';lock=json.loads((target/'source_lock.json').read_text())
    assert all(sha(ROOT/p)==h for p,h in lock.items()),'Profiling source drift'
    assert json.loads((ROOT/plan['stage_a_gate']).read_text())['status']=='PASS'
    marker=target/'run_started.json';write(marker,dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),plan=plan))
    cpu=min(os.sched_getaffinity(0));manifest=json.loads((target/'input_manifest.json').read_text());count=0
    for case in manifest['records']:
        assert sha(target/'inputs'/f"{case['tag']}.npz")==case['input_sha256']
        methods=['Exact complex']+(['Exact positive'] if case['phase']=='positive_real' else [])+['Proposed','Full-delay EXPP-I']
        for repeat in range(plan['repetitions']):
            for method in methods:
                cmd=[sys.executable,'-m','research.taes_baseline_redesign.samplewise_exact_ml.profile','worker','--tag',case['tag'],'--method',method,'--repeat',str(repeat),'--cpu',str(cpu)]
                log=target/f"worker_{case['tag']}_{method.replace(' ','_')}_r{repeat}.txt"
                try:
                    with log.open('x') as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=plan['safety_wall_seconds_per_call'])
                    if r.returncode:raise RuntimeError(f'Worker failed, see {log}')
                except Exception as e:
                    write(target/'failure.json',dict(tag=case['tag'],method=method,repeat=repeat,error=str(e),complete_scan=False,visited_delays=None))
                    raise
                count+=1;print('validation jobs',count,'/84',case['tag'],method,flush=True)
    assert count==84
    write(target/'completion.json',dict(status='completed',jobs=count,physical_observations=8,formal_test_runs=0,pruning=False))


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','worker']);p.add_argument('--tag');p.add_argument('--method');p.add_argument('--repeat',type=int);p.add_argument('--cpu',type=int)
    a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='run':run()
    else:worker(a.tag,a.method,a.repeat,a.cpu)


if __name__=='__main__':main()
