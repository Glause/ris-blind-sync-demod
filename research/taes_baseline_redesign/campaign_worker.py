"""Frozen per-record execution. Truth is used only by the evaluator."""
import json,time,os,resource,hashlib
from pathlib import Path
from dataclasses import asdict
import numpy as np
from .campaign_support import ROOT,case,verify_code
from .interfaces import Budget,jsonable
from .objective import Problem,evaluate_hard
from .campaign_fast import am,full_scan
from .methods.ga import solve as ga,GAConfig
from .campaign_memory import measured

LOCK=None;FOLDER=None;MODELS={}


def initialize(lock,folder,cnn=False):
    global LOCK,FOLDER,MODELS
    LOCK=lock;FOLDER=Path(folder);verify_code(lock) if 'code_hashes' in lock else None
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    import multiprocessing
    cpus=lock.get('worker_cpus',sorted(os.sched_getaffinity(0)))
    identity=multiprocessing.current_process()._identity
    os.sched_setaffinity(0,{cpus[(identity[0]-1 if identity else 0)%len(cpus)]})
    t=time.perf_counter();am(np.ones(3,complex),np.ones(3,complex),np.ones(3,complex),2)
    if cnn:
        import torch
        from ris_blind_sync.learning.cnn import CNN1D
        torch.set_num_threads(1)
        for item in lock['checkpoints']:
            model=CNN1D();model.load_state_dict(torch.load(ROOT/item['path'],map_location='cpu',weights_only=True));model.eval()
            MODELS[(item['family'],item['training_seed'])]=model
    # Startup/JIT is outside per-record latency, explicitly retained once per PID.
    FOLDER.mkdir(parents=True,exist_ok=True)
    (FOLDER/f'worker_{os.getpid()}.json').write_text(json.dumps({'warmup_and_import_seconds':time.perf_counter()-t,'cpu':list(os.sched_getaffinity(0))}))


def metric(c,k,m):
    if k is None or m is None:
        return dict(k=None,delay_error=None,hit=0,accuracy=0.,objective=None,gain=None,feasible_output=False),None
    from ris_blind_sync.solver.core import best_phase_acc,hard_quantize
    hard=hard_quantize(m);p=Problem(c['y'],c['x']);e=evaluate_hard(p,int(k),hard)
    return dict(k=int(k),delay_error=int(k-c['k_true']),hit=int(k==c['k_true']),accuracy=best_phase_acc(hard,c['truth'])[0],objective=e.objective,gain=[e.gain.real,e.gain.imag],feasible_output=True),hard


def ablations():
    from ris_blind_sync.solver.candidate_search import TAES_FINAL_PRESET
    variants={'Proposed':dict(TAES_FINAL_PRESET)}
    groups={'delay':('delay_method',['native_expp','direct_argmax']),
            'score':('candidate_score',['raw','profile','regularized','hard']),
            'penalty':('modulation_penalty',['homotopy','none','fixed_terminal']),
            'topK':('top_k',[1,4,8,17]),'radius':('search_half',[2,4,8,16]),'rounds':('am_iter',[1,2,3])}
    for name,(key,values) in groups.items():
        for value in values:variants[f'{name}:{value}']=dict(TAES_FINAL_PRESET)|{key:value}
    return variants


def validation_job(job):
    snr,seed,phase,config=job;c=case(snr,seed,phase);rows=[]
    for opt in range(5):
        r=ga(c['y'],c['x'],GAConfig(**config,seed=opt,trace=False),budget=Budget(max_seconds=LOCK['tuning_seconds']))
        row,_=metric(c,r.k,r.hard);rows.append(row|{'optimizer_seed':opt,'seconds':r.timing['total_seconds'],'work':r.work,'status':r.status.value})
    return dict(snr=snr,seed=seed,phase=phase,config=config,runs=rows)


def run_record(job):
    snr,seed,phase=job;path=FOLDER/'cases'/f'{phase}_{snr}_{seed}.npz'
    with np.load(path) as a:c={k:a[k] for k in ['y','x','truth']};c['k_true']=int(a['k_true'])
    c.update(snr=snr,seed=seed,phase=phase);rows=[];arrays={};cache={};variant_traces={}
    from ris_blind_sync.solver.candidate_search import solve_joint
    from ris_blind_sync.solver.core import build_sliding_matrix,stci_coarse,ls_expp_i,m_sign_init,hard_quantize
    from ris_blind_sync.learning.features import build_iq_context
    def add(name,k,m,elapsed,status='completed',**extras):
        row,hard=metric(c,k,m);tag=name.replace(':','_').replace('/','_')
        arrays[tag]=np.rint(np.angle(hard)/(np.pi/2)).astype(np.int8)%4
        rows.append(row|dict(method=name,seconds=float(elapsed),status=status,**extras))
    def demod(k):
        return ls_expp_i(c['y'][k:k+len(c['x'])],c['x'],m_sign_init(c['y'][k:k+len(c['x'])],c['x']),6.,2,60)[0]
    for name,config in LOCK['variants'].items():
        config_id=json.dumps(config,sort_keys=True)
        if config_id not in cache:
            r,elapsed,memory=measured(lambda:solve_joint(c['y'],c['x'],**config,trace=True,profile=True))
            cache[config_id]=(r,elapsed,memory)
        r,elapsed,memory=cache[config_id];fits=sum(len(s['selected']) for s in r['trace']['iterations'])
        add(name,r['k_est'],r['m_est_hard'],elapsed,work={'gradients':fits*config['ls_outer']*config['ls_inner'],'candidate_fits':fits,'delay_iterations':config['am_iter']*config['expp_inner'] if config['delay_method']=='native_expp' else 0},timing_components=r.get('timings_seconds',{}),**memory)
        if name=='Proposed':proposed=r;trace=r['trace']
        variant_traces[name]=[{key:value for key,value in stage.items() if key!='distribution'} for stage in r['trace']['iterations']]
    recall=[]
    for stage in trace['iterations']:
        local=list(range(max(0,stage['raw_delay']-8),min(len(c['y'])-len(c['x']),stage['raw_delay']+8)+1))
        ranked=np.array(stage['candidates'])[np.argsort(stage['fast_scores'])[::-1]]
        recall.append(dict(round=stage['iteration'],true_in_local=c['k_true'] in local,top1=c['k_true'] in ranked[:1],top4=c['k_true'] in ranked[:4],top8=c['k_true'] in ranked[:8],selected_hit=stage['selected_delay']==c['k_true'],stage=stage))
    t=time.perf_counter();Y=build_sliding_matrix(c['y'],len(c['x']));matrix_time=time.perf_counter()-t
    t=time.perf_counter();coarse=stci_coarse(Y,c['x']);stci_time=time.perf_counter()-t
    t=time.perf_counter();mf=int(np.argmax(abs(Y.conj().T@c['x'])**2));mf_time=time.perf_counter()-t
    for name,k,ls in [('MF',mf,False),('STCI-only',coarse,False),('STCI+LS',coarse,True)]:
        t=time.perf_counter()
        if ls:m=demod(k)
        else:
            z=c['y'][k:k+len(c['x'])]*np.conj(c['x']);phase0=np.angle(np.sum(z**4))/4;m=hard_quantize(z*np.exp(-1j*phase0))
        add(name,k,m,matrix_time+(mf_time if name=='MF' else stci_time)+time.perf_counter()-t)
    t=time.perf_counter();add('Oracle',c['k_true'],demod(c['k_true']),time.perf_counter()-t)
    import torch
    for (family,opt),model in MODELS.items():
        t=time.perf_counter();features=build_iq_context(c['y'],c['x'],proposed['k_est']);ft=time.perf_counter()-t
        t=time.perf_counter()
        with torch.inference_mode():delta=int(model(torch.from_numpy(features[None])).argmax(1))-8
        it=time.perf_counter()-t;k=int(np.clip(proposed['k_est']+delta,0,len(c['y'])-len(c['x'])))
        t=time.perf_counter();m=demod(k);dt=time.perf_counter()-t
        add(f'CNN:{family}:{opt}',k,m,rows[0]['seconds']+ft+it+dt,feature_seconds=ft,inference_seconds=it,redemod_seconds=dt)
    metadata=dict(snr=snr,seed=seed,phase=phase,k_true=c['k_true'],rows=rows,recall=recall,variant_traces=variant_traces,lock_id=LOCK['lock_id'],
                  process_peak_RSS_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  peak_memory_scope='worker lifetime RSS, includes loaded CNNs and shared imports; not attributable per solver')
    out=FOLDER/'base';out.mkdir(exist_ok=True)
    with (out/f'{phase}_{snr}_{seed}.json').open('x') as f:json.dump(metadata,f)
    with (out/f'{phase}_{snr}_{seed}.npz').open('xb') as f:np.savez_compressed(f,**arrays)
    return (phase,snr,seed)


def run_independent(job):
    snr,seed,phase=job
    with np.load(FOLDER/'cases'/f'{phase}_{snr}_{seed}.npz') as a:
        c={k:a[k] for k in ['y','x','truth']};c['k_true']=int(a['k_true'])
    rows=[];arrays={};traces={}
    for opt in range(5):
        for budget_name,seconds in list(LOCK['budgets'].items())+[('natural',None)]:
            r,elapsed,memory=measured(lambda:ga(c['y'],c['x'],GAConfig(**LOCK['GA'],seed=opt,trace=False),budget=Budget(max_seconds=seconds) if seconds else None))
            row,m=metric(c,r.k,r.hard);tag=f'GA_{opt}_{budget_name}';arrays[tag]=m if m is not None else np.array([],complex)
            rows.append(row|dict(method='GA',optimizer_seed=opt,budget=budget_name,seconds=elapsed,status=r.status.value,work=r.work,coverage=None,**memory))
            traces[tag]={'rng':r.rng,'best_objective_history':r.diagnostics['best_objective_history'],'initializations':r.initialization_sources}
        for budget_name,seconds in list(LOCK['budgets'].items())+([('natural',None)] if seed in LOCK['natural_am_seeds'] else []):
            r,elapsed,memory=measured(lambda:full_scan(c['y'],c['x'],seed=opt,seconds=seconds,iterations=LOCK['AM']['iterations'],starts=LOCK['AM']['starts'],order_mode='stci'))
            row,m=metric(c,r.get('k'),r.get('hard'));tag=f'AMDP_{opt}_{budget_name}';arrays[tag]=m if m is not None else np.array([],complex)
            rows.append(row|dict(method='AM-DP',optimizer_seed=opt,budget=budget_name,seconds=elapsed,status=r['status'],work=r['work'],coverage=r['coverage'],visited=r['visited'],complete_scan=r['complete_scan'],**memory))
            for key in ['trajectory','window_objectives','window_hard','window_iterations']:arrays[tag+'_'+key]=r[key]
    for budget_name,seconds in list(LOCK['budgets'].items())+([('natural',None)] if seed in LOCK['natural_expp_seeds'] else []):
        r,elapsed,memory=measured(lambda:full_scan(c['y'],c['x'],method='expp',seconds=seconds,order_mode='stci'))
        row,m=metric(c,r.get('k'),r.get('hard'));tag=f'FullEXPP_{budget_name}';arrays[tag]=m if m is not None else np.array([],complex)
        rows.append(row|dict(method='Full-delay EXPP-I',optimizer_seed=0,budget=budget_name,seconds=elapsed,status=r['status'],work=r['work'],coverage=r['coverage'],visited=r['visited'],complete_scan=r['complete_scan'],**memory))
        for key in ['trajectory','window_objectives','window_hard','window_iterations']:arrays[tag+'_'+key]=r[key]
    if seed in LOCK['nlp_seeds']:
        from .methods.trust_expp import solve_window
        from ris_blind_sync.solver.core import build_sliding_matrix,stci_coarse
        k=stci_coarse(build_sliding_matrix(c['y'],len(c['x'])),c['x'])
        for budget_name,seconds in list(LOCK['budgets'].items())+[('natural',LOCK['nlp_seconds'])]:
            r,elapsed,memory=measured(lambda:solve_window(c['y'],c['x'],k,seconds=seconds,maxiter=LOCK['NLP']['maxiter']))
            row,m=metric(c,k,r['hard']);tag=f'Trust_{budget_name}';arrays[tag]=m
            from .interfaces import jsonable
            traces[tag]=jsonable({key:r[key] for key in ['stages','preparation_seconds','complete_homotopy','lambda_path','continuous_comparison_objective']})
            rows.append(row|dict(method='Trust-constr fixed window',optimizer_seed=0,budget=budget_name,seconds=elapsed,status=r['status'],coverage=None,**memory))
    out=FOLDER/'independent';out.mkdir(exist_ok=True)
    with (out/f'{phase}_{snr}_{seed}.json').open('x') as f:json.dump(dict(snr=snr,seed=seed,phase=phase,rows=rows,traces=traces,lock_id=LOCK['lock_id'],process_peak_RSS_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),f)
    with (out/f'{phase}_{snr}_{seed}.npz').open('xb') as f:np.savez_compressed(f,**arrays)
    return (phase,snr,seed)
