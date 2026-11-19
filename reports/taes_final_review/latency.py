"""Pinned, warmed serial CPU pilot after throughput experiments, seed0 fixed."""
import json,os,time
import numpy as np
import torch
from ris_blind_sync import solve_joint,TAES_FINAL_PRESET,A2_FINAL_PRESET
from ris_blind_sync.learning.cnn import CNN1D
from ris_blind_sync.learning.inference import correct_window
from .run import OUT,P,case,write
from .engine import demod

def main():
    assert (OUT/'verification.json').exists()
    folder=OUT/'latency';folder.mkdir(exist_ok=False);torch.set_num_threads(1)
    allowed=os.sched_getaffinity(0);os.sched_setaffinity(0,{min(allowed)})
    models={}
    for family in P['phase_conditions']:
        model=CNN1D();model.load_state_dict(torch.load(OUT/f'cnn_training/{family}_init0/checkpoint.pth',map_location='cpu',weights_only=True));model.eval();models[family]=model
    configs={'frozen':A2_FINAL_PRESET,'direct_raw':dict(A2_FINAL_PRESET,delay_method='direct_argmax'),'confirmed':TAES_FINAL_PRESET}
    warm=case(-4,120000,'positive_real')
    for config in configs.values():solve_joint(warm['y'],warm['x'],**config)
    for model in models.values():correct_window(model,torch.device('cpu'),warm['y'],warm['x'],1500)
    rows=[]
    for phase in P['phase_conditions']:
        for snr in P['snrs']:
            for seed in range(120000,120010):
                c=case(snr,seed,phase)
                for name,config in configs.items():
                    tick=time.perf_counter();r=solve_joint(c['y'],c['x'],**config);elapsed=time.perf_counter()-tick
                    rows.append(dict(phase=phase,snr=snr,seed=seed,method=name,seconds=elapsed))
                for family,model in models.items():
                    tick=time.perf_counter();r=solve_joint(c['y'],c['x'],**TAES_FINAL_PRESET);k,_=correct_window(model,torch.device('cpu'),c['y'],c['x'],r['k_est']);demod(c['y'][k:k+320],c['x']);elapsed=time.perf_counter()-tick
                    rows.append(dict(phase=phase,snr=snr,seed=seed,method='CNN_'+family,seconds=elapsed))
    with (folder/'raw.jsonl').open('x') as f:
        for row in rows:f.write(json.dumps(row)+'\n')
    summary={}
    for phase in P['phase_conditions']:
        summary[phase]={}
        for snr in [None,*P['snrs']]:
            summary[phase]['pooled' if snr is None else str(snr)]={}
            for name in [*configs,*['CNN_'+f for f in models]]:
                vals=[r['seconds'] for r in rows if r['phase']==phase and r['method']==name and (snr is None or r['snr']==snr)]
                summary[phase]['pooled' if snr is None else str(snr)][name]=dict(n=len(vals),mean=float(np.mean(vals)),p50=float(np.percentile(vals,50)),p95=float(np.percentile(vals,95)))
    write(folder/'summary.json',dict(conditions=summary,logical_cpu=min(allowed),scope='One CPU thread pinned; 60 validation records per phase; fixed first training seed for latency; includes complete receiver, feature/CNN and corrected demodulation; excludes loading, generation, disk I/O. Small pilot not hard-real-time P95.'))

if __name__=='__main__':main()
