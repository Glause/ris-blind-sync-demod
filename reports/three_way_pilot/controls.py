"""Marginal Markov control and additional asynchronous-clock records."""
import json
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from evidence import evidence
from methods import duration_scores
from prepare import HERE, TASKS, cache_path, record
from pilot import Q, noise_var, shortlist, acc
from windows import solve


def evaluate_control(task):
    group,seed,snr = task
    c = record(*task)
    x,y,t = c['x'],c['y'],c['k0']
    if isinstance(group,int):
        rng = np.random.default_rng(seed+10471)
        offset = int(rng.integers(1,group))
        sequence = Q[rng.integers(4,size=len(x)//group+2)]
        truth = np.repeat(sequence,group)[offset:offset+len(x)]
        gain = 10**(snr/20)*np.exp(1j*np.random.default_rng(seed+99_999_999).uniform(-np.pi,np.pi))
        y[t:t+len(x)] += gain*x*(truth-c['m_true'])
        c['m_true'] = truth
        starts = shortlist(y,x,1)
    else:
        with np.load(cache_path(task)) as cache:
            starts,states,values = (cache[k] for k in ('starts','states','values'))
    z = y[starts[:,None]+np.arange(len(x))]*x.conj()/np.sqrt(noise_var(y))
    stats = {}
    row = dict(group=group,seed=seed,snr=snr,truth=t,covered=t in starts)
    if isinstance(group,int):
        states,values,_ = solve(z,sys.argv[1])
        stats,period = duration_scores(z,states,values)
        stats['mixture'] = np.logaddexp(stats['clock'],stats['renewal'])-np.log(2)
        row.update(offset=offset,period=int(period[stats['clock'].argmax()]))
    b = int(values.argmax())
    amplitude = abs(np.mean(z[b]*Q[states[b]].conj()))
    n = len(x)-1
    p = np.clip(np.count_nonzero(np.diff(states[b]))/n,.5/n,.75)
    stats['markov'] = evidence(z,amplitude,p,8)
    stats['potts'] = values
    results = {}
    for key,scores in stats.items():
        idx = int(scores.argmax())
        k = int(starts[idx])
        results[key] = dict(k=k,hit=k==t,error=abs(k-t),accuracy=float(acc(Q[states[idx]],c['m_true'])))
    row['results'] = results
    return row


if __name__ == '__main__':
    extra = [(period,seed,snr) for period in (13,20,31) for seed in range(6721100,6721108)
             for snr in (-6,-4,-2)]
    with ProcessPoolExecutor(5) as pool, (HERE/'controls.jsonl').open('w') as out:
        for row in pool.map(evaluate_control,TASKS+extra):
            print(json.dumps(row,allow_nan=False),file=out,flush=True)
