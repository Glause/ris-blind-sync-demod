"""Locked EXPP-I blind comparison on exactly the protected 1200 records."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import gzip,json,multiprocessing as mp
import resource
from time import perf_counter
import numpy as np
from ris_blind_sync.solver.core import build_sliding_matrix,stci_coarse,m_sign_init,score_window,hard_quantize,best_phase_acc
from ris_blind_sync.solver.candidate_search import solve_joint
from ris_blind_sync.evaluation.metrics import summarize_records
from ris_blind_sync.provenance import environment,sha256
from .runner import ROOT,OUT,PROTOCOL,data,worker_init
from . import modulation,delay


def method_configs():
    lock=json.loads((OUT/'validation_lock.json').read_text()); p=json.loads(PROTOCOL.read_text())
    choice=lock['oracle']['choices']
    names={'current_feasible_budget100':'negative_budget100_inner1','zero_selected':choice['zero'],
           'negative_selected':choice['negative'],'no_penalty_selected':choice['none'],
           'best_validation_selected':lock['oracle']['best']}
    return {name:p['oracle_configurations'][key] for name,key in names.items()},names,lock['delay']['selected']


def solve_variant(case,config,delay_family,diagnostics=True):
    start=perf_counter(); y,x=case['y'],case['x']; windows=build_sliding_matrix(y,len(x))
    k=stci_coarse(windows,x); mod=m_sign_init(windows[:,k],x)
    total_grad=0; histories=[]; candidate_rows=[]; modulation_grad=0
    for outer in range(3):
        located=delay.solve(y,x,mod,k,delay_family,trace=diagnostics); total_grad+=located['gradient_evaluations']
        raw=located['k']; candidates=np.arange(max(0,raw-8),min(windows.shape[1],raw+9))
        fast=np.asarray([score_window(windows[:,j],x,mod) for j in candidates])
        selected=candidates[np.argsort(fast)[::-1][:8]]
        best_score=-np.inf; best=None
        for j in selected:
            r=modulation.solve(windows[:,j],x,config,truth=case['truth'] if diagnostics else None,
                true_gain=10**(case['snr']/20) if diagnostics else None,trace=diagnostics)
            score=score_window(windows[:,j],x,r['m_cont']); total_grad+=r['gradient_evaluations']; modulation_grad+=r['gradient_evaluations']
            diagnostics={key:value for key,value in r.items() if key not in ['m_cont','m_hard','gain','trace']}
            candidate_rows.append({'outer_am':outer+1,'candidate':int(j),'score':float(score),**diagnostics})
            if score>best_score: best_score=score; best=(int(j),r)
        k,result=best; mod=result['m_cont']
        histories.append({'outer_am':outer+1,'raw_delay':raw,'selected_delay':k,'delay_stages':located['trace'],'modulation_stages':result['trace']})
    row={key:case[key] for key in ('snr','seed','k_true','sample_sha256')}
    row.update(k_est=int(k),accuracy_percent=best_phase_acc(result['m_hard'],case['truth'])[0],
        runtime_seconds=perf_counter()-start,gradient_evaluations=total_grad,
        modulation_gradient_evaluations=modulation_grad,window_gradient_evaluations=180,
        process_peak_rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        final_diagnostics={key:value for key,value in result.items() if key not in ['m_cont','m_hard','gain','trace']},
        candidate_diagnostics=candidate_rows)
    return row,result['m_cont'],histories


def one(case):
    configs,names,df=method_configs(); outputs={}; cache={}
    start=perf_counter(); ref=solve_joint(case['y'],case['x'],trace=True)
    row={key:case[key] for key in ('snr','seed','k_true','sample_sha256')}
    row.update(k_est=ref['k_est'],accuracy_percent=best_phase_acc(ref['m_est_hard'],case['truth'])[0],
       runtime_seconds=perf_counter()-start,gradient_evaluations=3060,modulation_gradient_evaluations=2880,
       window_gradient_evaluations=180,process_peak_rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    outputs['v3_reference']=(row,ref['m_est_cont'],ref['trace'])
    for name,config in configs.items():
        key=names[name]
        if key not in cache: cache[key]=solve_variant(case,config,df)
        outputs[name]=cache[key]
    return outputs


def summarize(records,reference='v3_reference'):
    summary={'per_snr':{},'pooled':{}}
    ref=records[reference]
    for name,rows in records.items():
        pairs=[{'seed':r['seed'],'snr':r['snr'],'k_true':r['k_true'],
          'k_math':ref[i]['k_est'],'acc_math':ref[i]['accuracy_percent'],
          'k_cnn':r['k_est'],'acc_cnn':r['accuracy_percent']} for i,r in enumerate(rows)]
        summary['pooled'][name]=summarize_records(pairs)
        summary['pooled'][name]['runtime_seconds']={key:float(func([r['runtime_seconds'] for r in rows])) for key,func in [('mean',np.mean),('p50',lambda a:np.percentile(a,50)),('p95',lambda a:np.percentile(a,95))]}
        for snr in [-4,-2,0,2,4,6]: summary['per_snr'].setdefault(str(snr),{})[name]=summarize_records([r for r in pairs if r['snr']==snr])
    common=[i for i in range(len(ref)) if all(rows[i]['k_est']==ref[i]['k_true'] for rows in records.values())]
    summary['all_method_common_hits']={'n':len(common),'accuracy_percent':{name:float(np.mean([rows[i]['accuracy_percent'] for i in common])) if common else None for name,rows in records.items()}}
    return summary


def main():
    lock=OUT/'validation_lock.json'; assert lock.exists()
    folder=OUT/'blind_test'; folder.mkdir(exist_ok=False); cases=data('test')
    configs,names,df=method_configs(); methods=['v3_reference',*configs]
    records={name:[] for name in methods}; iterates={name:[] for name in methods}; start=perf_counter(); provenance=environment()
    reference=json.loads((ROOT/json.loads(PROTOCOL.read_text())['test_reference_json']).read_text())['records']
    with ExitStack() as stack:
        points={name:stack.enter_context((folder/f'{name}.jsonl').open('x')) for name in methods}
        traces={name:stack.enter_context(gzip.open(folder/f'{name}.stages.jsonl.gz','xt',compresslevel=3)) for name in methods}
        with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn'),initializer=worker_init) as pool:
            for index,outputs in enumerate(pool.map(one,cases,chunksize=1)):
                for name,(row,m,history) in outputs.items():
                    if name=='v3_reference':
                        assert row['k_est']==reference[index]['k_math'] and row['accuracy_percent']==reference[index]['acc_math']
                    records[name].append(row); iterates[name].append(m)
                    points[name].write(json.dumps(row)+'\n')
                    traces[name].write(json.dumps({'snr':row['snr'],'seed':row['seed'],'history':history})+'\n')
                if (index+1)%100==0: print('blind',index+1,'/1200',f'{perf_counter()-start:.1f}s',flush=True)
    for name,m in iterates.items(): np.savez_compressed(folder/f'{name}.iterates.npz',m_cont=np.stack(m))
    summary=summarize(records); summary.update(provenance=provenance,protocol_sha256=sha256(PROTOCOL),validation_lock_sha256=sha256(lock),
         chosen_configs=names,chosen_delay=df,aliases={name:key for name,key in names.items() if list(names.values()).count(key)>1},elapsed_seconds=perf_counter()-start,
         runtime_scope='solver plus trace diagnostics, 8 CPU workers; file compression/disk I/O excluded')
    with (folder/'summary.json').open('x') as stream: json.dump(summary,stream,indent=2,allow_nan=False)
    print('saved',folder/'summary.json',flush=True)


if __name__=='__main__': main()
