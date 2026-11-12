"""Matched known/estimated-modulation delay diagnostics, separate from receiver tests."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import gzip,json,multiprocessing as mp
import resource
from time import perf_counter
import numpy as np
from ris_blind_sync.solver.core import build_sliding_matrix,stci_coarse,m_sign_init,best_phase_acc
from ris_blind_sync.provenance import environment,sha256
from .runner import OUT,PROTOCOL,data,worker_init
from . import delay,modulation
from .blind import summarize


def one(case):
    y,x=case['y'],case['x']; k=stci_coarse(build_sliding_matrix(y,len(x)),x)
    estimate=m_sign_init(y[k:k+len(x)],x); results={}
    config=json.loads(PROTOCOL.read_text())['oracle_configurations']['legacy_current_120']
    for mod,label in [(case['truth'],'known'),(estimate,'estimated')]:
        for name in ['native','positive','convex_negative','none','fixed','convex_negative_restricted']:
            restricted=name.endswith('_restricted'); family='convex_negative' if restricted else name
            result=delay.solve(y,x,mod,k,family,restricted=restricted,trace=True)
            phase=modulation.solve(y[result['k']:result['k']+len(x)],x,config,truth=case['truth'])
            u=result['u']; row={key:case[key] for key in ('snr','seed','k_true','sample_sha256')}
            row.update(k_est=result['k'],accuracy_percent=phase['accuracy_percent'],runtime_seconds=result['runtime_seconds'],
               gradient_evaluations=result['gradient_evaluations'],diagnostic_modulation_gradient_evaluations=120,
               process_peak_rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
               norm_ratio=float(u@u),distance_to_vertex=float(np.sqrt(max(0.,u@u+1-2*u.max()))),
               entropy=float(-np.sum(u[u>0]*np.log(u[u>0]))),
               mass_outside_gate=float(u[abs(np.arange(len(u))-k)>len(x)//2].sum()),
               final_modulation_diagnostics={key:value for key,value in phase.items() if key not in ['m_cont','m_hard','gain','trace']})
            results[f'{name}_{label}']=(row,u,result['trace'])
    return results


def main():
    assert (OUT/'validation_lock.json').exists()
    folder=OUT/'delay_test';folder.mkdir(exist_ok=False); cases=data('test')
    names=[f'{name}_{label}' for label in ['known','estimated'] for name in ['native','positive','convex_negative','none','fixed','convex_negative_restricted']]
    rows={name:[] for name in names}; arrays={name:[] for name in names}; started=perf_counter(); provenance=environment()
    with ExitStack() as stack:
        files={name:stack.enter_context((folder/f'{name}.jsonl').open('x')) for name in names}
        traces={name:stack.enter_context(gzip.open(folder/f'{name}.stages.jsonl.gz','xt',compresslevel=3)) for name in names}
        with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn'),initializer=worker_init) as pool:
            for index,results in enumerate(pool.map(one,cases,chunksize=1)):
                for name,(row,u,history) in results.items():
                    rows[name].append(row);arrays[name].append(u); files[name].write(json.dumps(row)+'\n')
                    traces[name].write(''.join(json.dumps({'snr':row['snr'],'seed':row['seed'],**h})+'\n' for h in history))
                if (index+1)%100==0:print('delay diagnostics',index+1,'/1200',f'{perf_counter()-started:.1f}s',flush=True)
    for name,values in arrays.items(): np.savez_compressed(folder/f'{name}.distributions.npz',u=np.stack(values))
    summary=summarize(rows,reference='native_estimated')
    summary.update(provenance=provenance,protocol_sha256=sha256(PROTOCOL),validation_lock_sha256=sha256(OUT/'validation_lock.json'),
      elapsed_seconds=perf_counter()-started,
      scope='Known-modulation is oracle assistance, not a usable blind receiver. Controlled schedules use 6x10 vanilla PG; native retains its FISTA/one-step continuation. Full gate vs support-restricted projection is labelled.',
      runtime_scope='Delay solver plus stage diagnostics, excludes the auxiliary 120-gradient demodulation; 8 CPU workers')
    with (folder/'summary.json').open('x') as stream: json.dump(summary,stream,indent=2,allow_nan=False)
    print('saved',folder/'summary.json',flush=True)


if __name__=='__main__':main()
