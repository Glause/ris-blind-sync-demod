"""Staged, non-overwriting EXPP diagnostics with matched saved inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
from time import perf_counter
import numpy as np
import torch
from ris_blind_sync import SimulationConfig,generate_synthetic_case
from ris_blind_sync.provenance import environment,sha256
from ris_blind_sync.solver.core import ls_expp_i,m_sign_init,best_phase_acc
from ris_blind_sync.evaluation.metrics import paired_bootstrap_difference
from . import modulation

ROOT=Path(__file__).resolve().parents[2]
_output=Path(os.environ.get('EXPP_DIAGNOSTICS_OUTPUT','results/expp_diagnostics_20261113'))
OUT=_output if _output.is_absolute() else ROOT/_output
PROTOCOL=ROOT/'research/diagnostic_protocol.json'


def data(split):
    p=json.loads(PROTOCOL.read_text()); cases=[]
    if split=='test':
        metadata=json.loads((ROOT/p['test_reference_json']).read_text())['records']
        with np.load(ROOT/p['test_input_archive']) as archive:
            arrays={key:archive[key] for key in ('y','x','truth')}
        for i,r in enumerate(metadata):
            cases.append({'snr':r['snr'],'seed':r['seed'],'k_true':r['k_true'],
                          'y':arrays['y'][i],'x':arrays['x'][i],'truth':arrays['truth'][i],
                          'sample_sha256':r['sample_sha256']})
    else:
        for snr in p['snrs']:
            for seed in range(p['validation_seed_start'],p['validation_seed_start']+p['oracle_validation_samples_per_snr']):
                c=generate_synthetic_case(SimulationConfig(snr_db=snr,seed=seed))
                digest=hashlib.sha256(c['y'].tobytes()+c['x'].tobytes()+c['m_true'].tobytes()).hexdigest()
                cases.append({'snr':snr,'seed':seed,'k_true':c['n_delay_true_1based']-1,
                              'y':c['y'],'x':c['x'],'truth':c['m_true'],'sample_sha256':digest})
    return cases


def worker_init():
    torch.set_num_threads(1)


def oracle_one(case):
    protocol=json.loads(PROTOCOL.read_text()); k=case['k_true']; x=case['x']; y=case['y'][k:k+len(x)]
    outputs={}
    for name,config in protocol['oracle_configurations'].items():
        result=modulation.solve(y,x,config,truth=case['truth'],true_gain=10**(case['snr']/20),trace=True)
        if name=='legacy_current_120':
            original,g=ls_expp_i(y,x,m_sign_init(y,x),6.,2,60)
            np.testing.assert_array_equal(original,result['m_cont']); assert g==result['gain']
        result.pop('gain'); result.pop('m_hard')
        result['process_peak_rss_kib']=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        outputs[name]=result
    identity={key:case[key] for key in ('snr','seed','k_true','sample_sha256')}
    return identity,outputs


def scalar_summary(rows):
    fields=['accuracy_percent','unpenalized_objective','penalized_objective','norm_ratio','qpsk_distance',
            'gain_error_four_state_aligned','gain_magnitude_error','gradient_evaluations','runtime_seconds','process_peak_rss_kib']
    summary={'n':len(rows)}
    for key in fields:
        values=np.asarray([r[key] for r in rows])
        summary[key]={'mean':float(values.mean()),'p50':float(np.percentile(values,50)),
                      'p95':float(np.percentile(values,95)),'max':float(values.max())}
    return summary


def oracle_summary(records):
    names=list(records); reference=records['legacy_current_120']; summary={'pooled':{},'per_snr':{}}
    seeds=sorted({r['seed'] for r in reference})
    for name,rows in records.items():
        summary['pooled'][name]=scalar_summary(rows)
        delta=np.asarray([r['accuracy_percent']-ref['accuracy_percent'] for r,ref in zip(rows,reference)])
        cluster=np.asarray([np.mean(delta[[i for i,r in enumerate(rows) if r['seed']==seed]]) for seed in seeds])
        summary['pooled'][name]['paired_accuracy_vs_legacy']=paired_bootstrap_difference(np.zeros(len(cluster)),cluster)
        for snr in [-4,-2,0,2,4,6]:
            sub=[r for r in rows if r['snr']==snr]; ref=[r for r in reference if r['snr']==snr]
            point=scalar_summary(sub)
            point['paired_accuracy_vs_legacy']=paired_bootstrap_difference([r['accuracy_percent'] for r in ref],[r['accuracy_percent'] for r in sub])
            summary['per_snr'].setdefault(str(snr),{})[name]=point
    return summary


def oracle(split,workers):
    assert json.loads((OUT/'sanity_report.json').read_text())['passed']
    if split=='test': assert (OUT/'validation_lock.json').exists(),'Lock all selection before test evaluation'
    folder=OUT/f'oracle_{split}'; folder.mkdir(exist_ok=False)
    cases=data(split); protocol=json.loads(PROTOCOL.read_text()); names=list(protocol['oracle_configurations'])
    provenance=environment(); start=perf_counter(); records={name:[] for name in names}; iterates={name:[] for name in names}
    with ExitStack() as stack:
        points={name:stack.enter_context((folder/f'{name}.jsonl').open('x')) for name in names}
        traces={name:stack.enter_context(gzip.open(folder/f'{name}.stages.jsonl.gz','xt',compresslevel=3)) for name in names}
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=worker_init) as pool:
            for index,(identity,outputs) in enumerate(pool.map(oracle_one,cases,chunksize=1)):
                for name,value in outputs.items():
                    iterates[name].append(value.pop('m_cont'))
                    history=value.pop('trace')
                    row=identity|value; records[name].append(row)
                    points[name].write(json.dumps(row,allow_nan=False)+'\n')
                    traces[name].write(''.join(json.dumps(identity|{'method':name}|stage,allow_nan=False)+'\n' for stage in history))
                if (index+1)%25==0: print('oracle',split,index+1,'/',len(cases),f'{perf_counter()-start:.1f}s',flush=True)
    for name,m in iterates.items():
        np.savez_compressed(folder/f'{name}.iterates.npz',m_cont=np.stack(m),snr=np.asarray([r['snr'] for r in records[name]]),seed=np.asarray([r['seed'] for r in records[name]]))
    summary=oracle_summary(records)
    summary.update(provenance=provenance,protocol_sha256=sha256(PROTOCOL),split=split,
        records_per_snr=50 if split=='validation' else 200,
        independent_seeds=50 if split=='validation' else 200,
        runtime_scope='solver plus stage diagnostics; file compression/write excluded; CPU workers='+str(workers),
        memory_scope='process RSS high-water mark, includes interpreter/runtime and earlier work in that worker',
        elapsed_seconds=perf_counter()-start)
    with (folder/'summary.json').open('x') as stream: json.dump(summary,stream,indent=2,allow_nan=False)
    if split=='validation':
        choices={}
        for family in ['zero','negative','none','below','above']:
            eligible=[name for name in names if name.startswith(family+'_budget100')]
            choices[family]=min(eligible,key=lambda n:(-summary['pooled'][n]['accuracy_percent']['mean'],summary['pooled'][n]['gradient_evaluations']['mean'],n))
        best=min(choices.values(),key=lambda n:(-summary['pooled'][n]['accuracy_percent']['mean'],summary['pooled'][n]['gradient_evaluations']['mean'],n))
        selected={'choices':choices,'best':best,'validation_summary_sha256':sha256(folder/'summary.json'),
                  'protocol_sha256':sha256(PROTOCOL),'rule':protocol['oracle_selection_rule']}
        with (folder/'selection.json').open('x') as stream: json.dump(selected,stream,indent=2)
        print('validation-selected',selected,flush=True)
    print('saved',folder/'summary.json',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('task',choices=['oracle_validation','oracle_test']);parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args(); oracle('validation' if args.task.endswith('validation') else 'test',args.workers)
