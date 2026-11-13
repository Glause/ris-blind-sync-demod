"""Strictly staged validation/test experiments with exclusive output directories."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import gzip
import json
import multiprocessing as mp
import resource
from time import perf_counter
import numpy as np
from .common import ROOT,HERE,OUT,P,data,identity,write_json,sha,provenance
from .model import stci_matrix_free,correlations,locate
from .receiver import demod,accuracy,solve,main_configs,all_configs
from .statistics import summarize

CONFIGS=MODE=None


def initialize(configs,mode):
    global CONFIGS,MODE
    CONFIGS,MODE=configs,mode


def oracle_one(case):
    tick=perf_counter();mod,gain=demod(case['y'],case['x'],case['k_true']);elapsed=perf_counter()-tick
    residual=case['y'][case['k_true']:case['k_true']+len(mod)]-gain*case['x']*mod
    row=identity(case)|dict(k_est=case['k_true'],accuracy_percent=accuracy(mod,case['truth']),
        runtime_seconds=elapsed,gain_real=float(gain.real),gain_imag=float(gain.imag),norm_ratio=float(np.vdot(mod,mod).real/len(mod)),
        phase_unpenalized_LS=float(.5*np.vdot(residual,residual).real+P['phase']['alpha']/2*np.sum(abs(np.diff(mod))**2)),
        window_gradient_evaluations=0,phase_gradient_evaluations=120,
        process_peak_rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),explicit_workspace_bound_bytes=int(20*mod.nbytes))
    return row,mod


def one(case):
    outputs={}
    if MODE=='blind':
        for name,config in CONFIGS.items():
            result=solve(case['y'],case['x'],config,trace=True)
            mod=result.pop('m_cont');u=result.pop('u');history=result.pop('history')
            result['last_window']['mass_at_true']=float(u[case['k_true']])
            outputs[name]=(identity(case)|result|dict(accuracy_percent=accuracy(mod,case['truth'])),mod,u,history)
    else:
        coarse,_=stci_matrix_free(case['y'],case['x'])
        from ris_blind_sync.solver.core import m_sign_init
        estimated=m_sign_init(case['y'][coarse:coarse+len(case['x'])],case['x'])
        for label,mod0 in [('known',case['truth']),('estimated',estimated)]:
            correlation=correlations(case['y'],case['x'],mod0)
            for name,config in CONFIGS.items():
                u,result,history=locate(correlation,len(mod0),coarse,config,trace=True)
                k=result['k'];tick=perf_counter();mod,gain=demod(case['y'],case['x'],k);phase_time=perf_counter()-tick
                row=identity(case)|result|dict(k_est=k,k_coarse=coarse,accuracy_percent=accuracy(mod,case['truth']),
                    mass_at_true=float(u[case['k_true']]),gain_real=float(gain.real),gain_imag=float(gain.imag),
                    phase_runtime_seconds=phase_time,window_gradient_evaluations=result['gradient_evaluations'],phase_gradient_evaluations=120,
                    process_peak_rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                    explicit_workspace_bound_bytes=result['workspace_upper_bound_bytes'])
                outputs[label+'__'+name]=(row,mod,u,history)
    return outputs


def oracle(split,workers):
    assert json.loads((OUT/'sanity.json').read_text())['passed']
    if split=='test':assert (OUT/'validation_lock.json').exists()
    folder=OUT/f'oracle_{split}';folder.mkdir(exist_ok=False)
    cases=data(split);rows=[];mods=[];start=perf_counter()
    with (folder/'records.jsonl').open('x') as stream,ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        for row,mod in pool.map(oracle_one,cases,chunksize=1):
            rows.append(row);mods.append(mod);stream.write(json.dumps(row)+'\n')
    with (folder/'modulation.npz').open('xb') as f:np.savez_compressed(f,m_cont=np.stack(mods))
    summary=summarize({'common_oracle':rows},{'common_oracle':'common_oracle'})
    summary.update(provenance=provenance(),elapsed_seconds=perf_counter()-start,
        scope='Window fixed to truth, identical demodulator shared by all methods; no parameter selection and no location claim.')
    write_json(folder/'summary.json',summary);print('saved',folder/'summary.json',flush=True)


def load_configs(split,mode):
    if split=='validation':return main_configs()
    return json.loads((OUT/'validation_lock.json').read_text())['test_configurations']


def reference_for(name,config,mode):
    if mode=='window':return 'direct'
    if config.get('H') in [0,16]:return 'direct_H'+str(config['H'])
    return 'direct_K'+str(config.get('K',8))


def evaluate(split,mode,workers):
    assert (OUT/f'oracle_{split}/summary.json').exists(),'Oracle stage must precede all window/blind experiments'
    if mode=='blind':assert (OUT/f'window_{split}/summary.json').exists()
    if split=='test':assert (OUT/'validation_lock.json').exists()
    folder=OUT/f'{mode}_{split}';folder.mkdir(exist_ok=False);configs=load_configs(split,mode)
    aliases={}
    if mode=='window':
        unique={};configs2={}
        for name,config in configs.items():
            c={k:v for k,v in config.items() if k not in ['K','H']};key=json.dumps(c,sort_keys=True)
            if key not in unique:
                unique[key]='direct' if c['kind']=='direct' else name;configs2[unique[key]]=c
            aliases[name]=unique[key]
        configs=configs2
    names=list(configs) if mode=='blind' else [label+'__'+name for label in ['known','estimated'] for name in configs]
    records={name:[] for name in names};mods={name:[] for name in names};us={name:[] for name in names};start=perf_counter()
    cases=data(split)
    with ExitStack() as stack:
        points={n:stack.enter_context((folder/f'{n}.jsonl').open('x')) for n in names}
        traces=stack.enter_context(gzip.open(folder/'trajectories.jsonl.gz','xt',compresslevel=3))
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=initialize,initargs=(configs,mode)) as pool:
            for index,outputs in enumerate(pool.map(one,cases,chunksize=1)):
                for name,(row,mod,u,history) in outputs.items():
                    records[name].append(row);mods[name].append(mod);us[name].append(u)
                    points[name].write(json.dumps(row,allow_nan=False)+'\n')
                    traces.write(json.dumps(identity(cases[index])|dict(method=name,history=history),allow_nan=False)+'\n')
                if (index+1)%30==0:print(mode,split,index+1,'/',len(cases),f'{perf_counter()-start:.1f}s',flush=True)
    for name in names:
        with (folder/f'{name}.iterates.npz').open('xb') as f:np.savez_compressed(f,u=np.stack(us[name]),m_cont=np.stack(mods[name]))
    if mode=='window':
        summary={}
        for label in ['known','estimated']:
            rows={n.split('__',1)[1]:r for n,r in records.items() if n.startswith(label+'__')}
            summary[label]=summarize(rows,{n:'direct' for n in rows})
    else:
        references={n:reference_for(n,c,mode) for n,c in configs.items()}
        # Validation includes K=1,8 only; final includes matching K4/H controls.
        summary=summarize(records,references)
    summary.update(provenance=provenance(),configs=configs,aliases=aliases,elapsed_seconds=perf_counter()-start,
        runtime_scope='8 one-thread CPU workers; window timing is optimization only, phase timing separate; blind timing is real per-call end-to-end including STCI and diagnostics, excluding output file I/O.')
    write_json(folder/'summary.json',summary)
    if mode=='blind' and split=='validation':
        choices={}
        for kind in ['one_d','structured']:
            choices[kind]=min(P['lambda_end_grid'],key=lambda lam:(
                -summary['pooled'][f'{kind}_l{lam}_K8']['metrics']['modulation_accuracy_percent']['mean'],
                -summary['pooled'][f'{kind}_l{lam}_K8']['metrics']['hit_rate_percent']['mean'],
                summary['pooled'][f'{kind}_l{lam}_K8']['metrics']['delay_mae']['mean'],lam))
        write_json(folder/'selection.json',dict(selected_lambdas=choices,rule=P['selection']))
        print('validation choices',choices,flush=True)
    print('saved',folder/'summary.json',flush=True)


def lock():
    assert not (OUT/'test_inputs.npz').exists(),'No test generation before parameter lock'
    inputs=[OUT/f'{mode}_validation/summary.json' for mode in ['oracle','window','blind']]
    assert all(p.exists() for p in inputs)
    selected=json.loads((OUT/'blind_validation/selection.json').read_text())
    record=selected|dict(protocol_sha256=sha(HERE/'protocol.json'),
        validation_sha256={str(p.relative_to(OUT)):sha(p) for p in inputs},provenance=provenance(),
        validation_protocol_sha256={str(p.relative_to(OUT)):json.loads(p.read_text())['provenance']['protocol_sha256'] for p in inputs},
        test_configurations=all_configs(selected['selected_lambdas']),
        code_sha256={name:sha(HERE/name) for name in ['model.py','receiver.py','common.py','statistics.py','run.py']},
        test_seeds=[P['test_seed_start'],P['test_seed_start']+P['test_samples_per_snr']-1],
        note='Commit this file BEFORE any fresh-test generation or evaluation. All ablations are diagnostic only.')
    write_json(OUT/'validation_lock.json',record);print(json.dumps(record,indent=2))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('task',choices=['oracle_validation','window_validation','blind_validation','lock','oracle_test','window_test','blind_test']);parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    if args.task=='lock':return lock()
    mode,split=args.task.split('_')
    oracle(split,args.workers) if mode=='oracle' else evaluate(split,mode,args.workers)


if __name__=='__main__':main()
