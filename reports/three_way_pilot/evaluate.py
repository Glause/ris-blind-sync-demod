"""Rerank identical shortlists, with common A2 phase estimates."""
import json
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
from prepare import TASKS, HERE, cache_path, record
from methods import shape_scores, duration_scores
from pilot import Q, noise_var, acc


def evaluate(task):
    c = record(*task)
    t = int(c['k0'])
    x,y = c['x'],c['y']
    with np.load(cache_path(task)) as cache:
        starts, states, values = (cache[k] for k in ('starts','states','values'))
        scores = dict(potts=values, cv1=cache['cv1'],cv4=cache['cv4'])
    z = y[starts[:,None]+np.arange(len(x))]*x.conj()/np.sqrt(noise_var(y))
    scores.update(shape_scores(y,x,starts,states))
    before = perf_counter()
    duration,period = duration_scores(z,states,values)
    elapsed = perf_counter()-before
    scores.update(duration)
    scores['mixture'] = np.logaddexp(scores['clock'],scores['renewal'])-np.log(2)
    top = values.argsort()[-4:]
    for key in ('cv1','cv4','pslr','islr','shape32','shape_all'):
        scores[key+'_top4'] = np.where(np.isin(np.arange(len(starts)),top),scores[key],-np.inf)
    outcomes = {}
    for name,stat in scores.items():
        b = int(stat.argmax())
        k = int(starts[b])
        outcomes[name] = dict(k=k,hit=k==t,error=abs(k-t),
                              accuracy=float(acc(Q[states[b]],c['m_true'])))
    assert all(np.isfinite(stat).all() for name,stat in scores.items() if not name.endswith('_top4'))
    return dict(group=task[0],seed=task[1],snr=task[2],truth=t,covered=t in starts,
                period=int(period[scores['clock'].argmax()]),duration_seconds=elapsed,results=outcomes,
                starts=starts.tolist(),scores={k:v.tolist() for k,v in scores.items() if not k.endswith('_top4')})


if __name__ == '__main__':
    with ProcessPoolExecutor(4) as pool, (HERE/'results.jsonl').open('w') as stream:
        for r in pool.map(evaluate,TASKS):
            print(json.dumps(r,allow_nan=False),file=stream,flush=True)
