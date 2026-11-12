"""Execute the frozen TAES extension on the retained, paired test arrays."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from ..config import SimulationConfig
from ..evaluation.metrics import summarize_records
from ..learning.inference import load_correction_model, correct_window
from ..provenance import environment, sha256
from ..solver.candidate_search import solve_joint
from ..solver.core import (build_sliding_matrix, stci_coarse, m_sign_init, expp_1d,
                          ls_expp_i, hard_quantize, best_phase_acc)

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL_PATH = ROOT / 'docs/TAES_EXTENSION_PROTOCOL.json'
OUT = ROOT / 'results/taes_extension_20261112'
_DATA = _OLD = _PROTOCOL = _MODEL = None


def initialize():
    global _DATA, _OLD, _PROTOCOL, _MODEL
    torch.set_num_threads(1)
    _PROTOCOL = json.loads(PROTOCOL_PATH.read_text())
    _OLD = json.loads((ROOT / _PROTOCOL['reference_evaluation']).read_text())['records']
    with np.load(ROOT / _PROTOCOL['source_test_archive']) as archive:
        _DATA = {key: archive[key] for key in archive.files}
    _MODEL = load_correction_model(ROOT / _PROTOCOL['checkpoint'], device='cpu')


def demodulate(y, x, k):
    window = y[k:k+len(x)]
    modulation, _ = ls_expp_i(window, x, m_sign_init(window, x), 6., 2, 60)
    return hard_quantize(modulation)


def direct_slice(y, x, k):
    z = y[k:k+len(x)] * np.conj(x)
    phase = np.angle(np.sum(z**4))/4.
    return hard_quantize(z * np.exp(-1j*phase))


def result(k, hard, truth):
    accuracy, _ = best_phase_acc(hard, truth)
    # Store compact four-state indices; retain full symbol sequences separately.
    states = (np.round(np.angle(hard)/(np.pi/2)).astype(np.int8) % 4).astype(np.uint8)
    return {'k_est': int(k), 'accuracy_percent': accuracy, 'states': states}


def evaluate_one(index, task):
    previous = _OLD[index]
    y, x, truth = (_DATA[key][index] for key in ('y', 'x', 'truth'))
    row = {key: previous[key] for key in ('snr', 'seed', 'k_true', 'sample_sha256')}
    preset = _PROTOCOL['solver']
    methods = {}
    if task == 'baselines':
        windows = build_sliding_matrix(y, len(x))
        coarse = stci_coarse(windows, x)
        mf = int(np.argmax(np.abs(windows.conj().T @ x)**2))
        methods['unmodulated_mf'] = result(mf, direct_slice(y,x,mf), truth)
        methods['stci_only'] = result(coarse, direct_slice(y,x,coarse), truth)
        methods['stci_ls'] = result(coarse, demodulate(y,x,coarse), truth)
        mathematical = solve_joint(y,x,**preset)
        np.testing.assert_array_equal(mathematical['m_est_hard'], _DATA['m_math'][index])
        assert mathematical['k_est'] == previous['k_math']
        methods['v3'] = result(mathematical['k_est'], mathematical['m_est_hard'], truth)
        k, delta = correct_window(*_MODEL, y,x,mathematical['k_est'])
        methods['v3_cnn'] = result(k,demodulate(y,x,k),truth)
        assert k == previous['k_cnn'] and methods['v3_cnn']['accuracy_percent'] == previous['acc_cnn']
        methods['oracle'] = result(previous['k_true'], demodulate(y,x,previous['k_true']), truth)
        _, raw = expp_1d(windows,x,m_sign_init(windows[:,coarse],x),coarse,len(x)//2,30)
        row.update(k_coarse=int(coarse), k_raw_training_centre=int(raw), cnn_delta=int(delta))
    elif task == 'ablation':
        for name, override in _PROTOCOL['ablation_variants'].items():
            if name == 'v3':
                methods[name] = result(previous['k_math'], _DATA['m_math'][index], truth)
            else:
                estimate = solve_joint(y,x,**(preset | override))
                methods[name] = result(estimate['k_est'], estimate['m_est_hard'], truth)
    row['methods'] = methods
    return row


def baseline_worker(index):
    return evaluate_one(index, 'baselines')


def ablation_worker(index):
    return evaluate_one(index, 'ablation')


def write_summary(records, task, started, provenance, symbols):
    keys = list(records[0]['methods'])
    summary = {'protocol_sha256': sha256(PROTOCOL_PATH), 'provenance': provenance,
               'source_signal_sha256': sha256(ROOT / _PROTOCOL['source_test_archive']),
               'checkpoint_sha256': sha256(ROOT / _PROTOCOL['checkpoint']),
               'samples_per_snr':200, 'snrs':_PROTOCOL['snrs'], 'method_order':keys,
               'records':records, 'per_snr':{}, 'pooled':{},
               'simulation_config':asdict(SimulationConfig()), 'elapsed_seconds':perf_counter()-started}
    for method in keys:
        paired = [{'seed':r['seed'], 'snr':r['snr'], 'k_true':r['k_true'],
                   'k_math':_OLD[i]['k_math'], 'acc_math':_OLD[i]['acc_math'],
                   'k_cnn':r['methods'][method]['k_est'], 'acc_cnn':r['methods'][method]['accuracy_percent']}
                  for i,r in enumerate(records)]
        summary['pooled'][method] = summarize_records(paired)
        for snr in summary['snrs']:
            summary['per_snr'].setdefault(str(snr), {})[method] = summarize_records([r for r in paired if r['snr']==snr])
    symbols_path = OUT / f'{task}.symbols.npz'
    np.savez_compressed(symbols_path, **{key:np.stack([s[key] for s in symbols]) for key in keys})
    summary['symbols_sha256'] = sha256(symbols_path)
    path = OUT / f'{task}.json'
    path.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('saved',path,flush=True)
    for key in keys:
        print(key, json.dumps(summary['pooled'][key]['cnn']), flush=True)
    return summary


def run(task, workers):
    OUT.mkdir(parents=True,exist_ok=True)
    initialize()
    started, provenance = perf_counter(), environment()
    records, symbols = [], []
    worker = baseline_worker if task == 'baselines' else ablation_worker
    with (OUT/f'{task}.records.jsonl').open('w') as stream:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'), initializer=initialize) as pool:
            for i,row in enumerate(pool.map(worker,range(1200),chunksize=2)):
                symbols.append({key:value.pop('states') for key,value in row['methods'].items()})
                records.append(row)
                stream.write(json.dumps(row)+'\n'); stream.flush()
                if (i+1)%50==0:
                    print(task, i+1, '/1200', f'{perf_counter()-started:.1f}s', flush=True)
    return write_summary(records,task,started,provenance,symbols)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=('baselines','ablation'))
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    run(args.task,args.workers)


if __name__ == '__main__':
    main()
