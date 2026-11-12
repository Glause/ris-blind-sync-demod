"""Independent full-size W cases on one GPU, with explicit worker-scoped timings."""
from concurrent.futures import ProcessPoolExecutor
import gzip,json,multiprocessing as mp
import resource
from time import perf_counter
import numpy as np
from scipy import sparse
import torch
from ris_blind_sync.solver.candidate_search import solve_joint
from ris_blind_sync.solver.core import m_sign_init,best_phase_acc
from ris_blind_sync.provenance import environment,sha256
from .runner import ROOT,OUT,PROTOCOL,data
from .window_runner import pipeline,configurations
from .blind import summarize
from . import window

_CASES=_REF=_CONFIGS=None


def init():
    global _CASES,_REF,_CONFIGS
    torch.set_num_threads(1); _CASES=data('test')
    p=json.loads(PROTOCOL.read_text()); _REF=json.loads((ROOT/p['test_reference_json']).read_text())['records']
    lock=json.loads((OUT/'validation_lock.json').read_text()); available=configurations()
    selected={family:available[name] for family,name in lock['window']['selected'].items()}
    _CONFIGS={'W_PPM':selected['PPM'],'W_PPM_TV':selected['PPM_TV'],'W_PPM_TV_ORDER':selected['PPM_TV_ORDER'],
       'W_ORIGINAL_MATCHED':{'family':'ORIGINAL_MATCHED'},'W_ORIGINAL_NATIVE_PORT':{'family':'ORIGINAL_NATIVE_PORT'},'ONE_D_MATCHED':{'family':'ONE_D_MATCHED'}}
    c=data('validation')[0]; m=m_sign_init(c['y'][c['k_true']:c['k_true']+320],c['x'])
    for _ in range(3): window.optimize(c['y'],c['x']*m,c['k_true'],end_lambda=.1,tv=.001,order=.1,stages=1,inner=1)


def save_matrix(method,stamp,w):
    path=OUT/'window_test/matrices'/method/f'{stamp}.npz'
    if path.exists(): raise FileExistsError(path)
    sparse.save_npz(path,w if sparse.issparse(w) else sparse.csc_matrix(w),compressed=True)
    return sha256(path)


def one(index):
    case=_CASES[index]; stamp=f'snr{case["snr"]}_seed{case["seed"]}'
    y,x=case['y'],case['x']; n,m=len(y),len(x); outputs={}
    start=perf_counter(); ref=solve_joint(y,x); k=ref['k_est']; mod=ref['m_est_cont']
    w=sparse.csc_matrix((np.ones(m),(k+np.arange(m),np.arange(m))),shape=(n,m))
    row={key:case[key] for key in ('snr','seed','k_true','sample_sha256')}
    accuracy=best_phase_acc(ref['m_est_hard'],case['truth'])[0]
    assert k==_REF[index]['k_math'] and accuracy==_REF[index]['acc_math']
    row.update(k_est=k,accuracy_percent=accuracy,hard_contiguous_k=k,hard_contiguous_accuracy_percent=accuracy,
       soft_assignment_accuracy_percent=accuracy,runtime_seconds=perf_counter()-start,
       window_gradient_evaluations=180,modulation_gradient_evaluations=2880,optimization_gradient_evaluations=3060,
       gradient_evaluations=3060,auxiliary_diagnostic_modulation_gradients=0,
       peak_cuda_allocated_bytes=0,process_peak_rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
       ppm_penalty=0.,collision_rate=0.,support_runs=1,hard_adjacent_order_violations=0,soft_order_penalty=0.,row_tv=2.,
       column_sum_max_error=0.,distance_to_contiguous=0.,k_row_peak=k,k_contiguous=k,
       matrix_sha256=save_matrix('v3_reference',stamp,w))
    outputs['v3_reference']=(row,{'m_primary':mod,'m_common':mod,'m_soft':mod},[])
    source=None
    for name,config in _CONFIGS.items():
        point,matrix,history=pipeline(case,config,trace=True,return_iterates=True)
        saved=point.pop('_iterates'); point['matrix_sha256']=save_matrix(name,stamp,matrix)
        outputs[name]=(point,saved,history)
        if name=='W_PPM_TV_ORDER': source=(point.copy(),saved,config)
    point,saved,config=source; kh=point['hard_contiguous_k']; start=perf_counter()
    hard=sparse.csc_matrix((np.ones(m),(kh+np.arange(m),np.arange(m))),shape=(n,m))
    for key in ['window_subproblem_final','window_raw_penalized_objective']:
        if key in point: point['upstream_'+key]=point.pop(key)
    z=y[kh:kh+m]; template=x*saved['m_common']
    score=float(abs(np.vdot(z,template))**2); scale=float(np.vdot(y,y).real*np.vdot(template,template).real)
    point.update(k_est=kh,accuracy_percent=point['hard_contiguous_accuracy_percent'],
       soft_assignment_accuracy_percent=point['hard_contiguous_accuracy_percent'],
       ppm_penalty=0.,collision_rate=0.,support_runs=1,hard_adjacent_order_violations=0,
       soft_order_penalty=0.,row_tv=2.,column_sum_max_error=0.,distance_to_contiguous=0.,k_row_peak=kh,k_contiguous=kh,
       alias_of='W_PPM_TV_ORDER physical-contiguous output',incremental_window_gradients=0,
       post_am_raw_correlation_score=score,post_am_data_scale=scale,post_am_normalized_score=score/max(scale,1e-20),
       post_am_normalized_objective=-score/max(scale,1e-20)+config['tv'],
       incremental_hardening_seconds=perf_counter()-start,matrix_sha256=save_matrix('W_PPM_HARD',stamp,hard))
    outputs['W_PPM_HARD']=(point,{key:saved['m_common'] for key in ('m_primary','m_common','m_soft')},[])
    return outputs


def main():
    assert (OUT/'blind_test/summary.json').exists(),'Complete Oracle and EXPP-I blind stages first'
    lock=OUT/'validation_lock.json'; assert lock.exists()
    folder=OUT/'window_test'; folder.mkdir(exist_ok=False)
    methods=['v3_reference','W_PPM','W_PPM_TV','W_PPM_TV_ORDER','W_ORIGINAL_MATCHED','W_ORIGINAL_NATIVE_PORT','ONE_D_MATCHED','W_PPM_HARD']
    for method in methods: (folder/'matrices'/method).mkdir(parents=True)
    records={name:[] for name in methods}; arrays={name:[] for name in methods}; start=perf_counter(); provenance=environment()
    with (folder/'records.jsonl').open('x') as points,gzip.open(folder/'stages.jsonl.gz','xt',compresslevel=3) as stages:
        with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),initializer=init) as pool:
            for index,outputs in enumerate(pool.map(one,range(1200),chunksize=1)):
                for name,(row,iterate,history) in outputs.items():
                    records[name].append(row); arrays[name].append(iterate)
                    points.write(json.dumps({'method':name,**row},allow_nan=False)+'\n'); points.flush()
                    stages.write(''.join(json.dumps({'method':name,'snr':row['snr'],'seed':row['seed'],**h},allow_nan=False)+'\n' for h in history))
                if (index+1)%10==0: print('W final test',index+1,'/1200',f'{perf_counter()-start:.1f}s',flush=True)
    for name,items in arrays.items(): np.savez_compressed(folder/f'{name}.iterates.npz',**{key:np.stack([r[key] for r in items]) for key in ('m_primary','m_common','m_soft')})
    common={name:[dict(r,k_est=r['hard_contiguous_k'],accuracy_percent=r['hard_contiguous_accuracy_percent']) for r in rows] for name,rows in records.items()}
    soft={name:[dict(r,k_est=r['k_row_peak'],accuracy_percent=r['soft_assignment_accuracy_percent']) for r in rows] for name,rows in records.items()}
    fields=['ppm_penalty','collision_rate','support_runs','hard_adjacent_order_violations','soft_order_penalty',
       'row_tv','distance_to_contiguous','peak_cuda_allocated_bytes','process_peak_rss_kib','gradient_evaluations',
       'optimization_gradient_evaluations','window_gradient_evaluations','modulation_gradient_evaluations','runtime_seconds']
    geometry={name:{key:{'mean':float(np.mean([r[key] for r in rows])),'p50':float(np.percentile([r[key] for r in rows],50)),
                         'p95':float(np.percentile([r[key] for r in rows],95)),'max':float(np.max([r[key] for r in rows]))} for key in fields} for name,rows in records.items()}
    summary={'provenance':provenance,'protocol_sha256':sha256(PROTOCOL),'validation_lock_sha256':sha256(lock),
       'primary':summarize(records),'common_physical_decoder':summarize(common),'relaxed_assignment_diagnostics':summarize(soft),
       'geometry_and_resources':geometry,'gpu_workers':4,'gpu_device':'cuda:1 NVIDIA RTX4090 float64',
       'runtime_scope':'Observed case latency under four concurrent GPU processes; includes diagnostics, excludes matrix compression. Serial latency is separately benchmarked on fixed validation representatives.',
       'aliases':{'W_PPM_HARD':'Projection/physical output of selected structured W; not an independent optimizer.'},
       'notes':['PPM variants feed common hard-contiguous decoded modulation to the next AM round; soft extraction is a separate diagnostic.',
                'Native historical port retains different alpha, centered STCI, AM/phase budgets and gradient discrepancy. Eigenvalues exploit the analytically equivalent unit-reference tridiagonal structure; timings are not MATLAB eig runtimes.'],
       'elapsed_seconds':perf_counter()-start}
    with (folder/'summary.json').open('x') as stream: json.dump(summary,stream,indent=2,allow_nan=False)
    print('saved',folder/'summary.json',flush=True)


if __name__=='__main__': main()
