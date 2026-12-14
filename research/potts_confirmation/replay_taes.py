"""Replay the locked campaigns and derive pulse-compression diagnostics."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

from campaign import build_tasks, make_case, run_method, worker

import numpy as np
from scipy.signal import correlate

from common import Q, best_phase_acc, build_sliding_matrix, stci_coarse
from potts import fourth_power_init
from sweep_segments import tasks as segment_tasks, worker as segment_worker


def compression(y, x, sequence):
    template = x * sequence
    return np.abs(correlate(y, template, mode="valid", method="fft")) / np.linalg.norm(template)


def delayed_slicer(y, x, mode):
    windows = build_sliding_matrix(y, len(x))
    k = stci_coarse(windows,x) if mode == "stci_slice" else int(np.argmax(compression(y,x,1)))
    indices = fourth_power_init((y[k:k+len(x)]*x.conj())[None,:])[0]
    return k,Q[indices]


def pulse_metrics(y, x, k0, reference, method, sequence, delay, identity):
    curve = compression(y, x, sequence)
    return dict(identity, block="compression", method=method, k0=k0, delay=delay,
                db=float(20*np.log10(max(curve[k0],1e-12)/reference)), peak=int(curve.argmax()))


def run_main(task):
    y, x, k0, truth = make_case(task)
    identity = {key:task[key] for key in ("seed","snr","gain")}
    rows, curves = [], []
    reference = compression(y,x,truth)[k0]
    for method in task["methods"]:
        metrics,k,sequence = run_method(method,y,x,k0,truth,return_estimate=True)
        rows.append(dict(metrics, **identity, block="main", method=method, hold=20, fs=4))
        if method != "expp":
            label = method if sequence is not None else "bare"
            curves.append(pulse_metrics(y,x,k0,reference,label,sequence if sequence is not None else 1,k,identity))
    return rows + curves


def run_slicers(task):
    y,x,k0,truth=make_case(task)
    identity={key:task[key] for key in ("seed","snr","gain")}
    reference=compression(y,x,truth)[k0]
    rows=[]
    for method in ("mf_slice","stci_slice"):
        start=perf_counter()
        k, sequence=delayed_slicer(y,x,method)
        elapsed_ms=(perf_counter()-start)*1e3
        rows.append(dict(identity, block="slicers", method=method, hit=bool(k==k0), mae=abs(k-k0),
                         acc=best_phase_acc(sequence,truth)[0],time_ms=elapsed_ms))
        rows.append(pulse_metrics(y,x,k0,reference,method,sequence,k,identity))
    return rows


def benchmark(out):
    """Time all displayed methods serially on the same 24 records."""
    methods=["prop","full","tv","stci_dp","mf_slice","stci_slice"]

    def measure(y,x,k0,truth,name):
        if not name.endswith("slice"):
            return run_method(name,y,x,k0,truth)
        then=perf_counter()
        k,sequence=delayed_slicer(y,x,name)
        ms=(perf_counter()-then)*1e3
        return dict(hit=bool(k==k0),mae=abs(k-k0),
                    acc=best_phase_acc(sequence,truth)[0],time_ms=ms)

    warm=make_case(dict(seed=3000000,snr=-4,gain="random_phase"))
    for name in methods:
        measure(*warm,name)
    rows=[]
    for gain in ("positive_real","random_phase"):
        for snr in (-4,-2,2):
            for seed in range(3000000,3000004):
                task=dict(seed=seed,snr=snr,gain=gain)
                data=make_case(task)
                j=(len(rows)//len(methods))%len(methods)
                for name in methods[j:]+methods[:j]:
                    rows.append(dict(task,method=name,**measure(*data,name)))
    with out.open("x") as stream:
        json.dump(rows,stream)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block",choices=("main","extra","segments","slicers","timing"))
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.block=="timing":
        benchmark(args.output/"timing.json")
        return
    main_tasks=[task for task in build_tasks() if task["block"]=="main"]
    function,tasks={
        "main":(run_main,main_tasks),
        "extra":(worker,[task for task in build_tasks() if task["block"]!="main"]),
        "segments":(segment_worker,segment_tasks()),
        "slicers":(run_slicers,main_tasks),
    }[args.block]
    with (args.output/(args.block+".jsonl")).open("x",buffering=1) as out, \
         ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,rows in enumerate(pool.map(function,tasks,chunksize=4),1):
            for row in rows:
                out.write(json.dumps(row)+"\n")
            if i%100==0 or i==len(tasks):
                print(args.block,i,len(tasks),flush=True)

if __name__=="__main__":
    main()
