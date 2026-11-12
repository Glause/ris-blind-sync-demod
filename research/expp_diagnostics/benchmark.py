"""Serial no-stage-trace timing on 12 fixed validation representatives."""
import json,resource
from time import perf_counter
import numpy as np
import torch
from ris_blind_sync.solver.core import build_sliding_matrix,stci_coarse,m_sign_init,expp_1d,ls_expp_i
from ris_blind_sync.solver.candidate_search import solve_joint
from ris_blind_sync.provenance import environment,sha256
from .runner import OUT,PROTOCOL,data
from .window_runner import configurations,pipeline
from .blind import method_configs,solve_variant
from . import modulation,window


def lean_one_d(case):
    y,x=case['y'],case['x']; start=perf_counter(); Y=build_sliding_matrix(y,len(x));k=stci_coarse(Y,x)
    m=m_sign_init(Y[:,k],x)
    for _ in range(3):
        _,k=expp_1d(Y,x,m,k,len(x)//2,60)
        m,g=ls_expp_i(Y[:,k],x,m_sign_init(Y[:,k],x),6.,2,60)
    return perf_counter()-start,int(k),m


def main():
    assert (OUT/'window_test/summary.json').exists(),'Benchmark after all throughput jobs finish'
    torch.set_num_threads(1)
    cases=[c for c in data('validation') if c['seed']<30002]
    p=json.loads(PROTOCOL.read_text()); lock=json.loads((OUT/'validation_lock.json').read_text())
    window_configs=configurations(); chosen={family:window_configs[key] for family,key in lock['window']['selected'].items()}
    methods={'W_PPM':chosen['PPM'],'W_PPM_TV':chosen['PPM_TV'],'W_PPM_TV_ORDER':chosen['PPM_TV_ORDER'],
             'W_ORIGINAL_MATCHED':{'family':'ORIGINAL_MATCHED'},'W_ORIGINAL_NATIVE_PORT':{'family':'ORIGINAL_NATIVE_PORT'},
             'ONE_D_MATERIALIZED_DIAGNOSTIC':{'family':'ONE_D_MATCHED'}}
    blind,aliases,df=method_configs(); rows=[]; folder=OUT/'serial_benchmark';folder.mkdir(exist_ok=False)
    warm=cases[0]; k=warm['k_true']; m=m_sign_init(warm['y'][k:k+320],warm['x'])
    for _ in range(3):window.optimize(warm['y'],warm['x']*m,k,end_lambda=.1,tv=.001,order=.1,stages=1,inner=1)
    for i,c in enumerate(cases):
        for name,cfg in p['oracle_configurations'].items():
            k=c['k_true']; r=modulation.solve(c['y'][k:k+320],c['x'],cfg,trace=False)
            rows.append({'group':'oracle','method':name,'snr':c['snr'],'seed':c['seed'],
                         'seconds':r['runtime_seconds'],'gradient_evaluations':r['gradient_evaluations'],'device':'CPU'})
        start=perf_counter(); solve_joint(c['y'],c['x']); elapsed=perf_counter()-start
        rows.append({'group':'blind','method':'v3_reference','snr':c['snr'],'seed':c['seed'],'seconds':elapsed,'device':'CPU'})
        for name,cfg in blind.items():
            r,_,_=solve_variant(c,cfg,df,diagnostics=False)
            rows.append({'group':'blind','method':name,'snr':c['snr'],'seed':c['seed'],'seconds':r['runtime_seconds'],'device':'CPU'})
        elapsed,k,m=lean_one_d(c)
        rows.append({'group':'window','method':'ONE_D_LEAN','snr':c['snr'],'seed':c['seed'],'seconds':elapsed,'device':'CPU'})
        for name,cfg in methods.items():
            r,w,_=pipeline(c,cfg,trace=False,return_iterates=True)
            rows.append({'group':'window','method':name,'snr':c['snr'],'seed':c['seed'],
                'seconds':r['primary_runtime_seconds'],'device':'CPU' if cfg['family']=='ONE_D_MATCHED' else 'cuda:1',
                'peak_cuda_allocated_bytes':r['peak_cuda_allocated_bytes'],
                'process_peak_rss_kib':r['process_peak_rss_kib']})
            if cfg['family']=='ONE_D_MATCHED':
                assert k==r['k_est']; np.testing.assert_array_equal(m,r['_iterates']['m_primary'])
        print('serial benchmark',i+1,'/',len(cases),flush=True)
    stats={}
    for row in rows: stats.setdefault(row['group'],{}).setdefault(row['method'],[]).append(row['seconds'])
    summary={group:{name:{'n':len(a),'mean_ms':float(np.mean(a)*1000),'p50_ms':float(np.percentile(a,50)*1000),
                    'p95_ms':float(np.percentile(a,95)*1000)} for name,a in methods.items()} for group,methods in stats.items()}
    document={'provenance':environment(),'protocol_sha256':sha256(PROTOCOL),'rows':rows,'summary':summary,
      'scope':'Serial validation-only, no per-stage trace; Oracle optimizer timing excludes final diagnostics. Blind/window primary loops retain final summaries and structural readout. Auxiliary W soft/common demodulations and disk I/O excluded from primary timer.',
      'one_d_note':'ONE_D_LEAN does not materialize an N-by-M W for diagnostic geometry; it is the proper low-dimensional timing reference. ONE_D_MATERIALIZED_DIAGNOSTIC measures that reporting overhead separately.',
      'memory_note':'CUDA allocated peak is per-call; CPU RSS remains a process high-water mark, not isolated per-method allocation.',
      'cpu_threads':1,'gpu':'RTX4090 cuda:1 float64','representatives':'First two validation seeds at each of six SNRs; no test-based selection.'}
    with (folder/'summary.json').open('x') as stream:json.dump(document,stream,indent=2)
    with (folder/'raw.jsonl').open('x') as stream:
        for row in rows:stream.write(json.dumps(row)+'\n')


if __name__=='__main__':main()
