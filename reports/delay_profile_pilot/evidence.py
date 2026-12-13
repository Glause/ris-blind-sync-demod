"""Exploratory delay reranking via forward probabilities at shared nuisance estimates."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

import numpy as np
from pilot import OUT, Q, case, candidates, noise_var, acc, fit


def evidence(z, magnitude, p, phases=16):
    # Equal phase weights over a QPSK fundamental interval. Common constants cancel.
    g = magnitude*np.exp(1j*np.arange(phases)*np.pi/(2*phases))
    prob = np.full((len(z),phases,4), .25)
    log_scale = np.zeros(prob.shape[:2])
    for sample in z.T:
        v = 2*sample[:,None]*g.conj()
        predicted = (1-4*p/3)*prob + p/3
        prob = predicted*np.exp(np.stack([v.real,v.imag,-v.real,-v.imag],axis=2))
        scale = prob.sum(axis=2)
        log_scale += np.log(scale)
        prob /= scale[:,:,None]
    return np.logaddexp.reduce(log_scale, axis=1)-np.log(phases)


def check():
    rng = np.random.default_rng(6590400)
    for m in range(2,8):
        paths = np.array(list(product(range(4), repeat=m)))
        jumps = np.count_nonzero(np.diff(paths,axis=1),axis=1)
        z = rng.normal(size=m)+1j*rng.normal(size=m)
        for p in (.02,.3,.75):
            weights = .25*(p/3)**jumps*(1-p)**(m-1-jumps)
            corr = Q[paths].conj()@z
            direct = np.mean([weights @ np.exp(2*(corr*np.exp(-1j*t*np.pi/32)).real)
                              for t in range(16)])
            np.testing.assert_allclose(evidence(z[None],1.,p),np.log(direct),atol=1e-10)


def rerank(r):
    c = case(r['seed'],r['snr'],True)
    x, y = c['x'], c['y']
    starts = np.array(r['starts'])
    k, path = candidates(y,x,1,starts)[0]
    assert k == r['rows']['A2']['k']
    lags = np.unique(np.r_[starts,k])
    z = np.stack([y[i:i+len(x)]*x.conj() for i in lags])/np.sqrt(noise_var(y))
    mag = abs(np.vdot(Q[path],z[lags==k][0]))/len(x)
    p = np.clip(np.count_nonzero(np.diff(path))/(len(path)-1),.5/(len(path)-1),.75)
    ranking = evidence(z,mag,p)
    best = int(ranking.argmax())
    lag = int(lags[best])
    if lag != k:
        path = fit(z[[best]])[0][0]
    return dict(seed=r['seed'],snr=r['snr'],truth=c['k0'],original=k,lag=lag,
                phase32=int(lags[evidence(z,mag,p,32).argmax()]),
                accuracy=float(acc(Q[path],c['m_true'])),p=float(p),magnitude=float(mag))


if __name__ == '__main__':
    check()
    records = list(map(json.loads,(OUT/'sim.jsonl').read_text().splitlines()))
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(rerank,records))
    Path(__file__).with_suffix('.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results))
