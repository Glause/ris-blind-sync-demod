"""Independent short-model enumeration, signal and masked-fit checks."""
import sys
from itertools import product
import numpy as np
from methods import duration_scores, shape_scores
from pilot import Q, pulse_compress
from prepare import predict


def check_durations():
    rng = np.random.default_rng(654032)
    z = rng.normal(size=8)+1j*rng.normal(size=8)
    mag = abs(z.mean())
    grid = mag*np.exp(1j*np.arange(4)*np.pi/8)

    def likelihood(lengths):
        paths = np.repeat(np.array(list(product(Q,repeat=len(lengths)))),lengths,axis=1)
        return np.exp(2*((paths.conj()@z)[:,None]*grid.conj()).real).mean()

    periods = []
    for d in (2,3,4):
        offsets = []
        for r in range(d):
            edges = np.unique(np.r_[0,np.arange(r,len(z),d),len(z)])
            offsets.append(likelihood(np.diff(edges)))
        periods.append(offsets)

    def renewal(lengths,remaining):
        if remaining == 0:
            return likelihood(lengths)
        return sum(renewal(lengths+[min(d,remaining)],max(remaining-d,0)) for d in (2,3,4))/3

    scores,_ = duration_scores(z[None],np.zeros((1,len(z)),int),np.array([0]),2,4,4)
    np.testing.assert_allclose(np.exp(scores['clock']),np.mean([np.mean(v) for v in periods]))
    np.testing.assert_allclose(np.exp(scores['aligned']),np.mean([v[0] for v in periods]))
    np.testing.assert_allclose(np.exp(scores['renewal']),renewal([],len(z)))


def check_shape():
    rng = np.random.default_rng(3030)
    y = rng.normal(size=120)+1j*rng.normal(size=120)
    x = np.exp(1j*np.arange(40)**2/32)
    starts = np.array([0,35,80])
    paths = rng.integers(4,size=(3,40))
    scores = shape_scores(y,x,starts,paths)
    for i,k in enumerate(starts):
        u = y.copy()
        u[k:k+len(x)] *= Q[paths[i]].conj()
        r = pulse_compress(u,x)
        main = abs(np.arange(len(r))-k)<4
        np.testing.assert_allclose(scores['pslr'][i],(r[k]/r[~main].max())**2)
        np.testing.assert_allclose(scores['islr'][i],sum(r[main]**2)/sum(r[~main]**2))
    clean = np.zeros_like(y)
    clean[35:75] = x*Q[paths[1]]
    clean_scores = shape_scores(clean,x,starts[1:2],paths[1:2])
    for key in ('shape_all','shape32'):
        np.testing.assert_allclose(clean_scores[key],1.)


def check_masked():
    rng = np.random.default_rng(98007)
    y = rng.normal(size=32)+1j*rng.normal(size=32)
    paths = np.array(list(product(Q,repeat=8)))
    for block in (1,4):
        scores = predict(y,np.ones(8),np.array([3]),sys.argv[1],block)
        possible = np.array([0.])
        for fold in range(4):
            train = np.arange(32)//block%4 != fold
            v = train[3:11]
            z = y[3:11]
            gain = paths[:,v].conj()@z[v]/sum(v)
            jumps = np.sum(paths[:,1:]!=paths[:,:-1],axis=1)
            p = np.clip(jumps/7,.5/7,.75)
            var = np.median(abs(y[train])**2)/np.log(2)
            scores_train = abs(gain)**2*sum(v)/var+(7-jumps)*np.log(1-p)+jumps*np.log(p/3)
            # Missing samples allow multiple equally likely switch positions.
            optimal = scores_train >= scores_train.max()-1e-6
            estimates = gain[optimal,None]*paths[optimal][:,~v]
            direct = np.sum(abs(z[~v])**2-abs(z[~v]-estimates)**2,axis=1)
            possible = np.unique((possible[:,None]+np.unique(direct)).ravel())
        assert np.min(abs(possible-scores[0])) < 1e-8


if __name__ == '__main__':
    check_durations()
    check_shape()
    check_masked()
    print('Duration, pulse-compression and masked-fit checks passed.')
