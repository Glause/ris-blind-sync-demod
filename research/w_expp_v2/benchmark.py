"""Serial validation latency and separately instrumented allocation measurements."""
import json
import resource
from time import perf_counter
import tracemalloc
import numpy as np
from .common import OUT,P,data,identity,write_json,provenance
from .receiver import solve


def main():
    assert (OUT/'blind_test/summary.json').exists(),'Finish throughput experiments before serial measurement'
    folder=OUT/'serial_benchmark';folder.mkdir(exist_ok=False)
    configs=json.loads((OUT/'validation_lock.json').read_text())['test_configurations']
    cases=[c for c in data('validation') if c['seed']<P['validation_seed_start']+10]
    # Warm on the same validation input; no timing or allocation observations are used for selection.
    for c in configs.values():solve(cases[0]['y'],cases[0]['x'],c,trace=False)
    rows=[];rng=np.random.default_rng(817)
    with (folder/'raw.jsonl').open('x') as f:
        for i,case in enumerate(cases):
            for name in rng.permutation(list(configs)):
                r=solve(case['y'],case['x'],configs[name],trace=False)
                row=identity(case)|dict(method=str(name),k_est=r['k_est'],runtime_seconds=r['runtime_seconds'],
                    stage_times_seconds=r['stage_times_seconds'],window_gradient_evaluations=r['window_gradient_evaluations'],
                    phase_gradient_evaluations=r['phase_gradient_evaluations'],process_peak_rss_kib=r['process_peak_rss_kib'],
                    explicit_workspace_bound_bytes=r['explicit_workspace_bound_bytes'])
                rows.append(row);f.write(json.dumps(row)+'\n')
            if (i+1)%10==0:print('serial',i+1,'/',len(cases),flush=True)
    names=list(configs);primary=['direct_K1','one_d_selected_K1','structured_selected_K1','direct_K8','one_d_selected_K8','structured_selected_K8']
    memory=[]
    for case in [c for c in cases if c['seed']==P['validation_seed_start']]:
        for name in primary:
            tracemalloc.start();r=solve(case['y'],case['x'],configs[name],trace=False)
            current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
            memory.append(identity(case)|dict(method=name,tracemalloc_peak_bytes=peak,tracemalloc_final_bytes=current))
    write_json(folder/'memory_allocations.json',dict(scope='Separate instrumented run; Python/NumPy traced allocations only, excludes prior interpreter/native-library arenas. These calls do not enter latency timings.',records=memory))
    def stats(a):return dict(n=len(a),mean=float(np.mean(a)),p50=float(np.percentile(a,50)),p95=float(np.percentile(a,95)))
    summary=dict(provenance=provenance(),n_cases=len(cases),method_order='fixed-seed permutation per input',pooled={},per_snr={})
    for snr in [None,*P['snrs']]:
        group={}
        for name in names:
            sub=[r for r in rows if r['method']==name and (snr is None or r['snr']==snr)]
            group[name]=dict(runtime_seconds=stats([r['runtime_seconds'] for r in sub]),
                stages={stage:stats([r['stage_times_seconds'][stage] for r in sub]) for stage in sub[0]['stage_times_seconds']})
        if snr is None:summary['pooled']=group
        else:summary['per_snr'][str(snr)]=group
    summary['scope']='Single CPU process, one numerical thread, no stage traces or truth metrics; actual complete receiver calls. n=60 validation pilot, not full-test/hard-real-time P95.'
    write_json(folder/'summary.json',summary);print('serial complete',flush=True)


if __name__=='__main__':main()
