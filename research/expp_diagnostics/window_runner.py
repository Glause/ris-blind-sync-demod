"""Validation-first full W experiments; all old data and production code are read-only."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter
import numpy as np
from scipy import sparse
import torch
from ris_blind_sync.solver.core import (build_sliding_matrix,stci_coarse,m_sign_init,
    ls_expp_i,hard_quantize,best_phase_acc)
from ris_blind_sync.solver.candidate_search import solve_joint
from ris_blind_sync.provenance import environment,sha256
from . import window,legacy_window,delay,modulation
from .runner import ROOT,OUT,PROTOCOL,data


def configurations():
    p=json.loads(PROTOCOL.read_text())['w']; configs={}
    for lam in p['lambda_end_grid']:
        configs[f'PPM_l{lam}']={'family':'PPM','end_lambda':lam,'tv':0.,'order':0.}
        for gamma in p['tv_grid']:
            configs[f'TV_l{lam}_g{gamma}']={'family':'PPM_TV','end_lambda':lam,'tv':gamma,'order':0.}
            for eta in p['order_grid']:
                configs[f'ORDER_l{lam}_g{gamma}_e{eta}']={'family':'PPM_TV_ORDER','end_lambda':lam,'tv':gamma,'order':eta}
    return configs


def demod(y,x,k):
    z=y[k:k+len(x)]
    return ls_expp_i(z,x,m_sign_init(z,x),6.,2,60)


def w_of_u(u,n,m):
    w=np.zeros((n,m)); starts=np.arange(len(u))
    for j in range(m): w[starts+j,j]=u
    return w


def pipeline(case,config,*,trace=False,return_iterates=False):
    started=perf_counter(); y,x,truth=case['y'],case['x'],case['truth']; n,m=len(y),len(x)
    family=config['family']; native=family=='ORIGINAL_NATIVE_PORT'
    coarse=legacy_window.coarse_matlab(y,x) if native else stci_coarse(build_sliding_matrix(y,m),x)
    k=coarse; mod=m_sign_init(y[k:k+m],x); w=None; histories=[]
    peak=0; count=0; mod_count=0; safety_floors=0; objective=None
    rounds=10 if native else 3
    for outer in range(rounds):
        if family in ('ORIGINAL_MATCHED','ORIGINAL_NATIVE_PORT'):
            w,info=legacy_window.optimize(y,x*mod,k,initial=w,trace=trace)
            k=info['geometry']['k_row_peak']
        elif family=='ONE_D_MATCHED':
            r=delay.solve(y,x,mod,k,'native',trace=trace)
            k=r['k']; w=w_of_u(r['u'],n,m)
            info={'trace':r['trace'],'gradient_evaluations':r['gradient_evaluations'],
                  'peak_cuda_allocated_bytes':0,'geometry':window.geometry(w)}
        else:
            w,info=window.optimize(y,x*mod,k,initial=w,trace=trace,
                end_lambda=config['end_lambda'],tv=config['tv'],order=config['order'])
            k=info['geometry']['k_contiguous']
        count+=info['gradient_evaluations']; peak=max(peak,info['peak_cuda_allocated_bytes'])
        if trace:
            for stage in info['trace']: histories.append({'outer_am':outer+1,**stage})
        if native:
            mod,g,floors,final_lambda=legacy_window.modulation_native(y[k:k+m],x,mod)
            safety_floors+=floors; mod_count+=300
        else:
            detailed=modulation.solve(y[k:k+m],x,json.loads(PROTOCOL.read_text())['oracle_configurations']['legacy_current_120'],trace=False)
            mod,g=detailed['m_cont'],detailed['gain']; final_lambda=detailed['final_lambda_repo']; mod_count+=120
        objective=modulation.values(y[k:k+m],x,mod,g,4. if native else 6.,final_lambda,truth,10**(case['snr']/20))
        if native:
            objective['historical_terminal_regularizer']=float(2*abs(mod[-1])**2)
            objective['historical_unpenalized_objective']=objective['unpenalized_objective']+objective['historical_terminal_regularizer']
            objective['historical_penalized_objective']=objective['penalized_objective']+objective['historical_terminal_regularizer']
        objective['final_lambda_repo']=final_lambda
    primary_elapsed=perf_counter()-started
    structure=info['geometry']
    # Preserve a common-demodulator hard-contiguous output even for historical controls.
    kc=structure['k_contiguous']; hard_mod,hard_gain=demod(y,x,kc)
    hard_accuracy=best_phase_acc(hard_quantize(hard_mod),truth)[0]
    soft_observation=w.T@y
    soft_mod,soft_gain=ls_expp_i(soft_observation,x,m_sign_init(soft_observation,x),6.,2,60)
    soft_accuracy=best_phase_acc(hard_quantize(soft_mod),truth)[0]
    row={key:case[key] for key in ('snr','seed','k_true','sample_sha256')}
    row.update(k_est=int(k),accuracy_percent=best_phase_acc(hard_quantize(mod),truth)[0],
       hard_contiguous_k=int(kc),hard_contiguous_accuracy_percent=hard_accuracy,
       soft_assignment_accuracy_percent=soft_accuracy,k_coarse=int(coarse),
       window_gradient_evaluations=int(count),modulation_gradient_evaluations=int(mod_count),
       auxiliary_diagnostic_modulation_gradients=240,optimization_gradient_evaluations=int(count+mod_count),
       gradient_evaluations=int(count+mod_count+240),
       runtime_seconds=perf_counter()-started,primary_runtime_seconds=primary_elapsed,peak_cuda_allocated_bytes=int(peak),
       process_peak_rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
       **structure,modulation_diagnostics=objective,historical_denominator_floor_hits=int(safety_floors))
    if info['trace']:
        final_stage=info['trace'][-1]
        row['window_subproblem_final']=final_stage
        if 'normalized_objective' in final_stage:
            row['window_raw_penalized_objective']=final_stage['normalized_objective']*info['data_scale']
        elif 'raw_penalized_objective' in final_stage:
            row['window_raw_penalized_objective']=final_stage['raw_penalized_objective']
    row['post_am_raw_correlation_score']=float(abs(np.vdot(y,w@(x*mod)))**2)
    row['post_am_data_scale']=float(np.vdot(y,y).real*np.vdot(x*mod,x*mod).real)
    row['post_am_normalized_score']=row['post_am_raw_correlation_score']/max(row['post_am_data_scale'],1e-20)
    if return_iterates:
        row['_iterates']={'m_primary':mod,'m_common':hard_mod,'m_soft':soft_mod}
    return row,w,histories


def replay_validation_matrices():
    """Audit/export W without replacing already-completed validation records."""
    folder=OUT/'window_validation'
    assert (folder/'summary.json').exists()
    target=folder/'matrices'; target.mkdir(exist_ok=False)
    records=[json.loads(line) for line in (folder/'records.jsonl').read_text().splitlines()]
    expected={(r['config'],r['snr'],r['seed']):r for r in records}
    p=json.loads(PROTOCOL.read_text()); cases=[c for c in data('validation') if c['seed']<p['validation_seed_start']+p['window_validation_samples_per_snr']]
    start=perf_counter()
    with (folder/'matrix_replay_audit.jsonl').open('x') as stream:
        for index,case in enumerate(cases):
            for name,config in configurations().items():
                row,w,_=pipeline(case,config,trace=False)
                ref=expected[(name,case['snr'],case['seed'])]
                assert row['hard_contiguous_k']==ref['hard_contiguous_k']
                assert row['hard_contiguous_accuracy_percent']==ref['hard_contiguous_accuracy_percent']
                path=target/f'{name}_snr{case["snr"]}_seed{case["seed"]}.npz'
                sparse.save_npz(path,sparse.csc_matrix(w),compressed=True)
                stream.write(json.dumps({'config':name,'snr':case['snr'],'seed':case['seed'],
                    'matrix_sha256':sha256(path),'identical_decision_and_accuracy':True})+'\n')
            if (index+1)%10==0: print('validation matrix replay',index+1,'/',len(cases),f'{perf_counter()-start:.1f}s',flush=True)


def point_stats(rows):
    error=np.asarray([abs(r['hard_contiguous_k']-r['k_true']) for r in rows]); acc=np.asarray([r['hard_contiguous_accuracy_percent'] for r in rows]); hit=error==0
    return {'n':len(rows),'delay_mae':float(error.mean()),'hit_rate_percent':float(100*hit.mean()),
            'modulation_accuracy_percent':float(acc.mean()),'conditional_accuracy_percent':float(acc[hit].mean()) if hit.any() else None,
            'runtime_mean_seconds':float(np.mean([r['runtime_seconds'] for r in rows]))}


def validation():
    assert json.loads((OUT/'sanity_report.json').read_text())['passed']
    assert (OUT/'oracle_validation/selection.json').exists(),'Oracle stage must precede window validation'
    folder=OUT/'window_validation'; folder.mkdir(exist_ok=False)
    protocol=json.loads(PROTOCOL.read_text()); cases=[c for c in data('validation') if c['seed']<protocol['validation_seed_start']+protocol['window_validation_samples_per_snr']]
    configs=configurations(); records={name:[] for name in configs}
    # Warm GPU/kernel setup on validation inputs only.
    warm=cases[0]; m=m_sign_init(warm['y'][warm['k_true']:warm['k_true']+320],warm['x'])
    window.optimize(warm['y'],warm['x']*m,warm['k_true'],end_lambda=.1,tv=.001,order=.1,stages=1,inner=1)
    start=perf_counter(); provenance=environment()
    with (folder/'records.jsonl').open('x') as points,gzip.open(folder/'stages.jsonl.gz','xt',compresslevel=3) as stages:
        for index,c in enumerate(cases):
            for name,config in configs.items():
                r,w,history=pipeline(c,config,trace=True); records[name].append(r)
                points.write(json.dumps({'config':name,**r})+'\n'); points.flush()
                stages.write(''.join(json.dumps({'config':name,'snr':c['snr'],'seed':c['seed'],**h})+'\n' for h in history))
            if (index+1)%5==0: print('W validation',index+1,'/',len(cases),f'{perf_counter()-start:.1f}s',flush=True)
    stats={name:point_stats(rows) for name,rows in records.items()}; selected={}
    for family in ('PPM','PPM_TV','PPM_TV_ORDER'):
        eligible=[name for name,c in configs.items() if c['family']==family]
        selected[family]=min(eligible,key=lambda n:(-stats[n]['modulation_accuracy_percent'],-stats[n]['hit_rate_percent'],stats[n]['delay_mae'],n))
    summary={'provenance':provenance,'protocol_sha256':sha256(PROTOCOL),'configs':configs,
             'stats':stats,'selected':selected,'selection_scope':'hard-contiguous physical output; validation only',
             'elapsed_seconds':perf_counter()-start}
    with (folder/'summary.json').open('x') as stream: json.dump(summary,stream,indent=2)
    print('W selected',selected,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('task',choices=['validation','export_validation'])
    args=parser.parse_args(); validation() if args.task=='validation' else replay_validation_matrices()


def test():
    """All physical outputs share the same decoder; relaxed outputs stay separate."""
    from .blind import summarize
    lock_path=OUT/'validation_lock.json'; assert lock_path.exists()
    lock=json.loads(lock_path.read_text()); available=configurations()
    selected={family:available[name] for family,name in lock['window']['selected'].items()}
    configs={'W_PPM':selected['PPM'],'W_PPM_TV':selected['PPM_TV'],'W_PPM_TV_ORDER':selected['PPM_TV_ORDER'],
        'W_ORIGINAL_MATCHED':{'family':'ORIGINAL_MATCHED'},'W_ORIGINAL_NATIVE_PORT':{'family':'ORIGINAL_NATIVE_PORT'},
        'ONE_D_MATCHED':{'family':'ONE_D_MATCHED'}}
    methods=['v3_reference',*configs,'W_PPM_HARD']
    folder=OUT/'window_test'; folder.mkdir(exist_ok=False)
    cases=data('test'); records={name:[] for name in methods}; iterates={name:[] for name in methods}
    paths={name:folder/'matrices'/name for name in methods}
    for path in paths.values(): path.mkdir(parents=True)
    provenance=environment(); start=perf_counter()
    reference=json.loads((ROOT/json.loads(PROTOCOL.read_text())['test_reference_json']).read_text())['records']
    # Warm kernels on validation only; no warm-up record enters reported test metrics.
    warm=data('validation')[0]; wm=m_sign_init(warm['y'][warm['k_true']:warm['k_true']+320],warm['x'])
    for _ in range(3): window.optimize(warm['y'],warm['x']*wm,warm['k_true'],end_lambda=.1,tv=.001,order=.1,stages=1,inner=1)
    with (folder/'records.jsonl').open('x') as points,gzip.open(folder/'stages.jsonl.gz','xt',compresslevel=3) as stages:
        for index,case in enumerate(cases):
            stamp=f'snr{case["snr"]}_seed{case["seed"]}'
            t0=perf_counter(); baseline=solve_joint(case['y'],case['x'])
            k=baseline['k_est']; m=baseline['m_est_cont']; n=len(case['y']); pulse=len(case['x'])
            w=sparse.csc_matrix((np.ones(pulse),(k+np.arange(pulse),np.arange(pulse))),shape=(n,pulse))
            point={key:case[key] for key in ('snr','seed','k_true','sample_sha256')}
            point.update(k_est=k,accuracy_percent=best_phase_acc(baseline['m_est_hard'],case['truth'])[0],
                hard_contiguous_k=k,hard_contiguous_accuracy_percent=best_phase_acc(baseline['m_est_hard'],case['truth'])[0],
                soft_assignment_accuracy_percent=best_phase_acc(baseline['m_est_hard'],case['truth'])[0],
                runtime_seconds=perf_counter()-t0,window_gradient_evaluations=180,modulation_gradient_evaluations=2880,
                gradient_evaluations=3060,optimization_gradient_evaluations=3060,auxiliary_diagnostic_modulation_gradients=0,
                peak_cuda_allocated_bytes=0,process_peak_rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                ppm_penalty=0.,collision_rate=0.,support_runs=1,hard_adjacent_order_violations=0,soft_order_penalty=0.,row_tv=2.,
                column_sum_max_error=0.,distance_to_contiguous=0.,k_row_peak=k,k_contiguous=k)
            assert k==reference[index]['k_math'] and point['accuracy_percent']==reference[index]['acc_math']
            matrix_path=paths['v3_reference']/f'{stamp}.npz'; sparse.save_npz(matrix_path,w)
            point['matrix_sha256']=sha256(matrix_path); records['v3_reference'].append(point)
            iterates['v3_reference'].append({'m_primary':m,'m_common':m,'m_soft':m})
            points.write(json.dumps({'method':'v3_reference',**point})+'\n')
            hard_source=None
            for name,config in configs.items():
                row,matrix,history=pipeline(case,config,trace=True,return_iterates=True)
                saved=row.pop('_iterates'); iterates[name].append(saved)
                matrix_path=paths[name]/f'{stamp}.npz'
                sparse.save_npz(matrix_path,sparse.csc_matrix(matrix),compressed=True)
                row['matrix_sha256']=sha256(matrix_path); records[name].append(row)
                points.write(json.dumps({'method':name,**row},allow_nan=False)+'\n'); points.flush()
                stages.write(''.join(json.dumps({'method':name,'snr':case['snr'],'seed':case['seed'],**stage},allow_nan=False)+'\n' for stage in history))
                if name=='W_PPM_TV_ORDER': hard_source=(row.copy(),saved)
            row,saved=hard_source; t0=perf_counter(); kh=row['hard_contiguous_k']
            hard=sparse.csc_matrix((np.ones(pulse),(kh+np.arange(pulse),np.arange(pulse))),shape=(n,pulse))
            matrix_path=paths['W_PPM_HARD']/f'{stamp}.npz'; sparse.save_npz(matrix_path,hard)
            row.update(k_est=kh,accuracy_percent=row['hard_contiguous_accuracy_percent'],
                ppm_penalty=0.,collision_rate=0.,support_runs=1,hard_adjacent_order_violations=0,
                soft_order_penalty=0.,row_tv=2.,column_sum_max_error=0.,distance_to_contiguous=0.,
                matrix_sha256=sha256(matrix_path),alias_of='W_PPM_TV_ORDER common-contiguous output',
                incremental_window_gradients=0,incremental_hardening_seconds=perf_counter()-t0)
            records['W_PPM_HARD'].append(row); iterates['W_PPM_HARD'].append({key:saved['m_common'] for key in ('m_primary','m_common','m_soft')})
            points.write(json.dumps({'method':'W_PPM_HARD',**row},allow_nan=False)+'\n'); points.flush()
            if (index+1)%10==0: print('W final test',index+1,'/1200',f'{perf_counter()-start:.1f}s',flush=True)
    for name,items in iterates.items():
        np.savez_compressed(folder/f'{name}.iterates.npz',**{key:np.stack([r[key] for r in items]) for key in ('m_primary','m_common','m_soft')})
    primary=summarize(records)
    common={name:[dict(r,k_est=r['hard_contiguous_k'],accuracy_percent=r['hard_contiguous_accuracy_percent']) for r in rows] for name,rows in records.items()}
    summary={'provenance':provenance,'protocol_sha256':sha256(PROTOCOL),'validation_lock_sha256':sha256(lock_path),
       'selected_configs':configs,'primary':primary,'common_physical_decoder':summarize(common),
       'aliases':{'W_PPM_HARD':'Hardens selected structured W; physical decoding is already common in primary research controls.'},
       'elapsed_seconds':perf_counter()-start,'runtime_scope':'serial GPU W optimization + CPU LS + diagnostics; disk compression excluded in per-record latency',
       'cpu_gpu_note':'W methods cuda:1 RTX4090 float64; ONE_D/V3 use single-thread NumPy. Native port has historical unequal AM/phase budgets; common-decoder table holds final phase recovery fixed.'}
    with (folder/'summary.json').open('x') as stream: json.dump(summary,stream,indent=2,allow_nan=False)
    print('saved',folder/'summary.json',flush=True)
