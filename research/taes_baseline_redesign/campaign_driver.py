"""Gated validation, freeze, paired-data creation, and immutable execution."""
import argparse,json,os,time,hashlib,subprocess,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import numpy as np
from .campaign_support import ROOT,HERE,SNRS,write,sha,case,checkpoint_gate,audit_history,code_identity,verify_code,environment
from .campaign_memory import measured
from .campaign_worker import initialize,validation_job,run_record,run_independent,ablations


def am_validation_job(job):
    from .campaign_worker import LOCK,FOLDER,metric
    from .campaign_fast import full_scan
    snr,seed,phase,config=job;c=case(snr,seed,phase);rows=[];arrays={}
    for opt in range(5):
        r=full_scan(c['y'],c['x'],seed=opt,order_mode='stci',**config)
        row,hard=metric(c,r['k'],r['hard']);rows.append(row|dict(optimizer_seed=opt,seconds=r['seconds'],status=r['status'],work=r['work'],coverage=r['coverage']))
        arrays[f'window_objectives_{opt}']=r['window_objectives'];arrays[f'trajectory_{opt}']=r['trajectory'];arrays[f'hard_{opt}']=r['hard']
    tag=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:8]
    with (FOLDER/f'am_val_{phase}_{snr}_{seed}_{tag}.npz').open('xb') as f:np.savez_compressed(f,**arrays)
    return dict(snr=snr,seed=seed,phase=phase,config=config,runs=rows)


def validation_cnn_case(folder):
    import torch
    from ris_blind_sync.learning.cnn import CNN1D
    from ris_blind_sync.learning.features import build_iq_context
    from ris_blind_sync.solver.core import ls_expp_i,m_sign_init,hard_quantize
    torch.set_num_threads(1)
    c=case(-2,120000,'positive_real')
    with np.load(folder/'qualitative_outputs.npz') as z:k=int(z['proposed_k'])
    item=next(v for v in checkpoint_gate() if v['family']=='positive_real' and v['training_seed']==0)
    model=CNN1D();model.load_state_dict(torch.load(ROOT/item['path'],map_location='cpu',weights_only=True));model.eval()
    with torch.inference_mode():delta=int(model(torch.from_numpy(build_iq_context(c['y'],c['x'],k)[None])).argmax(1))-8
    k=int(np.clip(k+delta,0,len(c['y'])-len(c['x'])))
    m,_=ls_expp_i(c['y'][k:k+len(c['x'])],c['x'],m_sign_init(c['y'][k:k+len(c['x'])],c['x']),6.,2,60)
    with (folder/'qualitative_CNN.npz').open('xb') as f:np.savez_compressed(f,CNN=hard_quantize(m),CNN_k=k)


def pool_map(fun,jobs,lock,folder,workers,cnn=False):
    results=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=initialize,initargs=(lock,str(folder),cnn)) as pool:
        futures={pool.submit(fun,j):j for j in jobs}
        for future in as_completed(futures):
            try:results.append(future.result())
            except Exception:
                failure=dict(job=futures[future],traceback=traceback.format_exc(),stage=fun.__name__)
                p=Path(folder)/'execution_failures';p.mkdir(exist_ok=True)
                (p/f'{fun.__name__}_{len(results)}.json').write_text(json.dumps(failure,indent=2))
                raise
            if len(results)%max(1,min(20,len(jobs)//5))==0:print(fun.__name__,len(results),'/',len(jobs),flush=True)
    return results


def validate(folder,workers):
    from ris_blind_sync.solver.candidate_search import solve_joint,TAES_FINAL_PRESET
    from ris_blind_sync.solver.core import build_sliding_matrix,stci_coarse
    from .campaign_fast import full_scan,am
    from .methods.trust_expp import solve_window
    folder.mkdir(exist_ok=False);checks=checkpoint_gate();audit=audit_history()
    write(folder/'checkpoint_gate.json',checks);write(folder/'seed_audit.json',audit)
    am(np.ones(3,complex),np.ones(3,complex),np.ones(3,complex),2)
    records=[];timings=[]
    for phase in ['positive_real','uniform_phase']:
        for snr in SNRS:
            c=case(snr,120000,phase)
            with (folder/f'val_{phase}_{snr}.npz').open('xb') as f:np.savez_compressed(f,**{k:c[k] for k in ['y','x','truth','k_true']})
            solve_joint(c['y'],c['x'],**TAES_FINAL_PRESET)
            r,elapsed,mem=measured(lambda:solve_joint(c['y'],c['x'],**TAES_FINAL_PRESET,trace=True,profile=True))
            timings.append(elapsed);records.append(dict(snr=snr,phase=phase,seconds=elapsed,memory=mem,k=r['k_est']))
    t0=float(np.median(timings));write(folder/'proposed_profile.json',dict(records=records,median_seconds=t0))
    lock={'worker_cpus':sorted(os.sched_getaffinity(0)),'tuning_seconds':10*t0}
    configs=[dict(population=p,generations=g,stall_generations=s,initialization=init) for p,g,s in [(32,200,50),(64,500,100),(128,1000,100)] for init in ['energy','stci']]
    jobs=[(snr,120000,phase,cfg) for cfg in configs for phase in ['positive_real','uniform_phase'] for snr in SNRS]
    ga_rows=pool_map(validation_job,jobs,lock,folder,workers);write(folder/'GA_validation.json',ga_rows)
    am_configs=[dict(starts=1,iterations=6),dict(starts=2,iterations=12)]
    jobs=[(snr,120000,phase,cfg) for cfg in am_configs for phase in ['positive_real','uniform_phase'] for snr in SNRS]
    am_rows=pool_map(am_validation_job,jobs,lock,folder,workers);write(folder/'AM_validation.json',am_rows)
    def pick(rows,configs):
        scored=[]
        for cfg in configs:
            runs=[z for r in rows if r['config']==cfg for z in r['runs']]
            scored.append(dict(config=cfg,accuracy=float(np.mean([r['accuracy'] for r in runs])),hit=float(np.mean([r['hit'] for r in runs])),MAE=float(np.mean([abs(r['delay_error']) for r in runs])),seconds=float(np.mean([r['seconds'] for r in runs]))))
        return min(scored,key=lambda z:(-z['accuracy'],-z['hit'],z['MAE'],z['seconds'])),scored
    chosen_ga,scores_ga=pick(ga_rows,configs);chosen_am,scores_am=pick(am_rows,am_configs)
    expensive=[]
    for phase in ['positive_real','uniform_phase']:
        c=case(-2,120000,phase)
        r,elapsed,mem=measured(lambda:full_scan(c['y'],c['x'],method='expp',order_mode='stci'))
        expensive.append(dict(method='Full-delay EXPP-I',phase=phase,seconds=elapsed,coverage=r['coverage'],memory=mem))
        k=stci_coarse(build_sliding_matrix(c['y'],len(c['x'])),c['x'])
        r,elapsed,mem=measured(lambda:solve_window(c['y'],c['x'],k,seconds=30,maxiter=50))
        from .interfaces import jsonable
        write(folder/f'NLP_validation_{phase}.json',jsonable(r));expensive.append(dict(method='Trust-constr',phase=phase,seconds=elapsed,status=r['status'],complete_homotopy=r['complete_homotopy'],memory=mem))
    per_am=chosen_am['seconds']*5;per_expp=float(np.mean([z['seconds'] for z in expensive if z['method']=='Full-delay EXPP-I']))
    natural_n=min(200,max(1,int(10800/(12*max(per_am,per_expp)))))
    write(folder/'validation_decision.json',dict(GA=chosen_ga['config'],AM=chosen_am['config'],GA_scores=scores_ga,AM_scores=scores_am,
        budgets={'low':t0,'medium':3*t0,'high':10*t0},natural_shared_n=natural_n,
        natural_resource_ceiling_CPU_seconds_per_method=10800,projection_seconds_per_record={'AM_all_five_seeds':per_am,'EXPP':per_expp},expensive_profile=expensive,
        qualitative_case={'snr':-2,'seed':120000,'phase':'positive_real','rule':'first prespecified validation record; not outcome selected'}))
    from .methods.ga import solve as ga,GAConfig
    c=case(-2,120000,'positive_real');math=solve_joint(c['y'],c['x'],**TAES_FINAL_PRESET)
    g=ga(c['y'],c['x'],GAConfig(**chosen_ga['config'],seed=0,trace=False))
    a=full_scan(c['y'],c['x'],seed=0,order_mode='stci',**chosen_am['config'])
    with (folder/'qualitative_outputs.npz').open('xb') as f:
        np.savez_compressed(f,y=c['y'],x=c['x'],truth=c['truth'],k_true=c['k_true'],
            proposed=math['m_est_hard'],proposed_k=math['k_est'],GA=g.hard,GA_k=g.k,AMDP=a['hard'],AMDP_k=a['k'])
    validation_cnn_case(folder)


def freeze(validation):
    v=json.loads((validation/'validation_decision.json').read_text());audit=json.loads((validation/'seed_audit.json').read_text());seeds=audit['test_seeds']
    cores={}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        pair=((topology/'physical_package_id').read_text(),(topology/'core_id').read_text());cores.setdefault(pair,cpu)
    lock=dict(protocol_sha256=sha(HERE/'FINAL_EXPERIMENT_CAMPAIGN.md'),GA=v['GA'],AM=v['AM'],NLP={'maxiter':50},budgets=v['budgets'],
        test_seeds=seeds,SNRs=SNRS,phases=['positive_real','uniform_phase'],optimizer_seeds=list(range(5)),variants=ablations(),
        natural_am_seeds=seeds[:v['natural_shared_n']],natural_expp_seeds=seeds[:v['natural_shared_n']],nlp_seeds=seeds[:3],nlp_seconds=30.,
        worker_cpus=list(cores.values()),workers_per_stage=min(24,len(cores)),checkpoints=json.loads((validation/'checkpoint_gate.json').read_text()),
        code_hashes=code_identity(),environment=environment(),validation_decision=v,bootstrap_replicates=10000,bootstrap_seed=1729,
        primary_comparisons={'comparators':['GA','AM-DP'],'budget':'natural','endpoints':['hit','accuracy'],'phases':['positive_real','uniform_phase'],
        'multiplicity':'Holm across 8 pooled tests; paired null-centred seed-cluster bootstrap p; pointwise percentile95 plus Bonferroni99.375 CI'},
        failure_policy='missing feasible output: hit=0 accuracy=0 as failure-inclusive endpoints; MAE/objective only feasible with denominators; never discard failure rows',
        clock_policy='cooperative wall-clock; overshoot measured; initialization and memory monitor included; JIT/import/model warmup separately recorded',
        scan_order='stable descending observation-only STCI over ALL legal delays; no gate and no Proposed seed',
        statistics_unit='signal record seed; optimizer/training seeds averaged within record, never additional independent samples')
    lock_id=__import__('hashlib').sha256(json.dumps(lock,sort_keys=True).encode()).hexdigest()[:12];lock['lock_id']=lock_id
    target=HERE/'configs'/f'campaign_locked_{lock_id}.json';write(target,lock)
    print('LOCK',target,flush=True)


def generate(lock,folder):
    verify_code(lock)
    root=folder/'cases';root.mkdir(parents=True,exist_ok=False);hashes=[]
    for seed in lock['test_seeds']:
        for snr in SNRS:
            base=case(snr,seed,'positive_real');rot=case(snr,seed,'uniform_phase')
            clean=np.zeros_like(base['y']);k=base['k_true'];clean[k:k+len(base['x'])]=10**(snr/20)*base['x']*base['truth']
            np.testing.assert_allclose(rot['y']-np.exp(1j*rot['phi'])*clean,base['y']-clean,atol=1e-12)
            assert base['k_true']==rot['k_true'];np.testing.assert_array_equal(base['truth'],rot['truth'])
            for c in [base,rot]:
                p=root/f"{c['phase']}_{snr}_{seed}.npz"
                with p.open('xb') as f:np.savez_compressed(f,**{key:c[key] for key in ['y','x','truth','k_true','phi']})
                hashes.append(dict(file=str(p.relative_to(folder)),sha256=sha(p),seed=seed,snr=snr,phase=c['phase'],sample_sha256=c['sample_sha256']))
    write(folder/'input_manifest.json',dict(lock_id=lock['lock_id'],generation_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),records=hashes))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['validate','freeze','generate','base','independent','analyse']);parser.add_argument('--folder',required=True);parser.add_argument('--lock');parser.add_argument('--workers',type=int,default=24);args=parser.parse_args();folder=Path(args.folder)
    if args.stage=='validate':validate(folder,args.workers);return
    if args.stage=='freeze':freeze(folder);return
    lock=json.loads(Path(args.lock).read_text());verify_code(lock)
    if args.stage=='generate':
        rel=str(Path(args.lock).resolve().relative_to(ROOT))
        assert subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)==Path(args.lock).read_bytes(),'Lock must be committed before generation'
        generate(lock,folder);return
    if args.stage=='analyse':
        from .campaign_analysis import analyse
        analyse(folder,lock);return
    jobs=[(snr,seed,phase) for phase in lock['phases'] for snr in SNRS for seed in lock['test_seeds']]
    fun=run_record if args.stage=='base' else run_independent
    results=pool_map(fun,jobs,lock,folder,args.workers,cnn=args.stage=='base')
    write(folder/f'{args.stage}_completion.json',dict(lock_id=lock['lock_id'],completed=len(results),expected=len(jobs)))


if __name__=='__main__':main()
