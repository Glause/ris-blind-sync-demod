"""Fixed-record traces and serial, synchronized runtime measurements."""
import argparse
import json
import os
import platform
from time import perf_counter
import numpy as np
import torch
from ..learning.features import build_iq_context
from ..learning.inference import correct_window
from ..provenance import environment, sha256
from ..solver.candidate_search import solve_joint
from . import taes_extension as base


def cases():
    base.initialize(); protocol=base._PROTOCOL
    cases=[]; arrays={}
    for item in protocol['examples']:
        index=next(i for i,r in enumerate(base._OLD) if r['snr']==item['snr'] and r['seed']==item['seed'])
        previous=base._OLD[index]; y,x,truth=(base._DATA[k][index] for k in ('y','x','truth'))
        estimate=solve_joint(y,x,**protocol['solver'],trace=True)
        k_cnn,delta=correct_window(*base._MODEL,y,x,estimate['k_est'])
        m_cnn=base.demodulate(y,x,k_cnn)
        assert k_cnn==previous['k_cnn'] and estimate['k_est']==previous['k_math']
        cases.append(item|{'k_true':previous['k_true'],'k_math':estimate['k_est'],'k_cnn':k_cnn,'cnn_delta':delta,'trace':estimate['trace']})
        for key,value in {'y':y,'x':x,'truth':truth,'m_math':estimate['m_est_hard'],'m_cnn':m_cnn}.items():
            arrays[f"{item['name']}_{key}"]=value
    path=base.OUT/'cases.signals.npz'; np.savez_compressed(path,**arrays)
    (base.OUT/'cases.json').write_text(json.dumps({'protocol_sha256':sha256(base.PROTOCOL_PATH),
       'provenance':environment(),'cases':cases,'signals_sha256':sha256(path)},indent=2)+'\n')
    print('saved fixed examples',[(x['name'],x['seed']) for x in cases],flush=True)


def timed_call():
    pass


def timing():
    base.initialize(); protocol=base._PROTOCOL
    before_affinity=sorted(os.sched_getaffinity(0)); cpu=before_affinity[0]; os.sched_setaffinity(0,{cpu})
    torch.set_num_threads(1)
    rows=[]
    for i in range(12):
        y,x=(base._DATA[key][i] for key in ('y','x'))
        r=solve_joint(y,x,**protocol['solver'],profile=True)
        correct_window(*base._MODEL,y,x,r['k_est'])
        base.demodulate(y,x,r['k_est'])
    model,device=base._MODEL
    for i,previous in enumerate(base._OLD):
        y,x=(base._DATA[key][i] for key in ('y','x'))
        start=perf_counter(); r=solve_joint(y,x,**protocol['solver'],profile=True)
        math_elapsed=perf_counter()-start
        feature_start=perf_counter(); feature=build_iq_context(y,x,r['k_est'])
        feature_elapsed=perf_counter()-feature_start
        inference_start=perf_counter()
        with torch.inference_mode():
            delta=int(model(torch.from_numpy(feature[None])).argmax(1).item())-8
        k_cnn=int(np.clip(r['k_est']+delta,0,len(y)-len(x)))
        inference_elapsed=perf_counter()-inference_start
        demod_start=perf_counter(); hard=base.demodulate(y,x,k_cnn)
        demod_elapsed=perf_counter()-demod_start
        e2e=perf_counter()-start
        assert k_cnn==previous['k_cnn']
        row={'snr':previous['snr'],'seed':previous['seed'],**r['timings_seconds'],
             'mathematical_e2e':math_elapsed,'cnn_feature':feature_elapsed,'cnn_inference':inference_elapsed,
             'corrected_demodulation':demod_elapsed,'cnn_e2e':e2e}
        row['other_overhead']=e2e-sum(row[k] for k in ('window_matrix','stci','expp','candidate_screening','ls_expp_i','cnn_feature','cnn_inference','corrected_demodulation'))
        assert row['other_overhead']>=0
        rows.append(row)
        if (i+1)%200==0: print('timing',i+1,'/1200',flush=True)
    keys=protocol['timing']['cpu_stages']+['other_overhead']
    def summarize(rs):
        return {key:{'mean_ms':float(np.mean([r[key] for r in rs])*1000),
                     'p50_ms':float(np.percentile([r[key] for r in rs],50)*1000),
                     'p95_ms':float(np.percentile([r[key] for r in rs],95)*1000)} for key in keys}
    cpu_name=next((line.split(':',1)[1].strip() for line in open('/proc/cpuinfo') if line.startswith('model name')),platform.processor())
    report={'provenance':environment(),'protocol_sha256':sha256(base.PROTOCOL_PATH),
            'device':'CPU','cpu_model':cpu_name,'cpu_affinity':[cpu],'original_affinity':before_affinity,
            'numpy_blas_threads':os.environ.get('OPENBLAS_NUM_THREADS'),'torch_threads':torch.get_num_threads(),
            'n_records':1200,'warmup':12,'component_scope':'STCI once; EXPP/screening/LS sums over all 3 outer iterations; candidate LS includes initialization and scoring; CNN inference includes tensor creation, forward, argmax and clipping.',
            'excludes':protocol['timing']['exclude'],'records':rows,'pooled':summarize(rows),
            'per_snr':{str(snr):summarize([r for r in rows if r['snr']==snr]) for snr in protocol['snrs']}}
    (base.OUT/'timing.json').write_text(json.dumps(report,indent=2)+'\n')
    os.sched_setaffinity(0,set(before_affinity))
    # CUDA is used only in this supplementary inference benchmark, never training or test selection.
    if torch.cuda.is_available():
        dev=torch.device('cuda:2'); gpu_model=type(model)().to(dev); gpu_model.load_state_dict(model.state_dict()); gpu_model.eval()
        feature=build_iq_context(base._DATA['y'][0],base._DATA['x'][0],base._OLD[0]['k_math'])
        with torch.inference_mode():
            for _ in range(30): gpu_model(torch.from_numpy(feature[None]).to(dev))
            torch.cuda.synchronize(dev)
            times=[]
            for i,row in enumerate(base._OLD):
                feature=build_iq_context(base._DATA['y'][i],base._DATA['x'][i],row['k_math'])
                torch.cuda.synchronize(dev); start=perf_counter()
                gpu_model(torch.from_numpy(feature[None]).to(dev)).argmax(1).item()
                torch.cuda.synchronize(dev); times.append(perf_counter()-start)
        report['gpu_supplement']={'device_index':2,'device_name':torch.cuda.get_device_name(dev),
           'n':len(times),'warmup':30,'scope':'synchronized host latency: H2D+forward+argmax; CPU feature construction excluded',
           'times_seconds':times,'mean_ms':float(np.mean(times)*1000),'p50_ms':float(np.percentile(times,50)*1000),'p95_ms':float(np.percentile(times,95)*1000)}
    else:
        report['gpu_supplement']={'available':False}
    (base.OUT/'timing.json').write_text(json.dumps(report,indent=2)+'\n')
    print('saved serial CPU timing and GPU supplement',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('task',choices=('cases','timing'))
    args=parser.parse_args(); cases() if args.task=='cases' else timing()
