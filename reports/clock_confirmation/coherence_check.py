"""Post-hoc second-order score on the same STCI shortlists as SCML."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
from analyze_clock import load
from campaign_clock import HERE, SNRS
from pilot import Q, case, shortlist, noise_var
from methods import duration_scores


def quadratic(z, periods):
    result = np.sum(abs(z)**2, axis=1)
    for h in range(1, min(z.shape[1], max(periods))):
        weight = np.maximum(1-h/periods, 0).mean()
        result += 2*weight*np.sum(z[:, h:]*z[:, :-h].conj(), axis=1).real
    return result


def verify():
    rng = np.random.default_rng(208)
    z = rng.normal(size=(4,31)) + 1j*rng.normal(size=(4,31))
    periods = np.arange(3,14)
    explicit = np.zeros(len(z))
    for d in periods:
        for r in range(d):
            cuts = np.unique(np.r_[0, np.arange(r,z.shape[1],d), z.shape[1]])
            explicit += np.sum(abs(np.add.reduceat(z,cuts[:-1],axis=1))**2,axis=1)/(d*len(periods))
    np.testing.assert_allclose(quadratic(z,periods),explicit,rtol=1e-12)
    # Shrinking the common amplitude should recover the same coefficient.
    small = 1e-2*z
    scores,_ = duration_scores(small,np.zeros(small.shape,int),np.arange(len(z)),3,13)
    amp = abs(small[-1].mean())
    np.testing.assert_allclose(scores['clock']/(amp*1e-2)**2,explicit,rtol=1e-5)


def verify_gap():
    # Enumerate the four-state symbols on a grid with partial edge intervals.
    m = 11
    indices = np.arange(m)
    blocks = (indices+2)//4
    symbols = Q[np.indices((4,)*4).reshape(4,-1).T]
    reference = np.exp(1j*np.pi*indices**2/(4*m))
    signal = np.pad(symbols[:,blocks]*reference,((0,0),(m,m)))
    periods = np.arange(2,7)
    for lag in range(-m,m+1):
        z = signal[:,m+lag:m+lag+m]*reference.conj()
        # Unit signal power. The noise contribution M cancels in the mean gap.
        expected = m-abs(lag)
        overlap = blocks[max(lag,0):min(m,m+lag)]
        for h in range(1,max(periods)):
            count = np.count_nonzero(overlap[h:]==overlap[:-h])
            weight = np.maximum(1-h/periods,0).mean()
            expected += 2*weight*count*np.cos(2*np.pi*lag*h/(4*m))
        np.testing.assert_allclose(quadratic(z,periods).mean(),expected,atol=1e-11)


def replay(row):
    c = case(row['seed'],row['snr'],True)
    x,y = c['x'],c['y']
    starts = shortlist(y,x,1)
    assert (c['k0'] in starts)==row['covered'] and row['clock'] in starts
    z = y[starts[:,None]+np.arange(len(x))]*x.conj()/np.sqrt(noise_var(y))
    k = int(starts[quadratic(z,np.arange(8,49)).argmax()])
    return dict(seed=row['seed'],snr=row['snr'],truth=row['truth'],clock=row['clock'],quadratic=k)


if __name__=='__main__':
    verify()
    verify_gap()
    with ProcessPoolExecutor(8) as pool:
        results = list(pool.map(replay,load()['main']))
    (HERE/'coherence.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results))
    for snr in SNRS:
        rows = [r for r in results if r['snr']==snr]
        print(snr, sum(r['quadratic']==r['truth'] for r in rows),sum(r['clock']==r['truth'] for r in rows))
