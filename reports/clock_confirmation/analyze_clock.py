"""Verify completion and compute paired statistics on the locked task set."""
import hashlib
import json
from pathlib import Path

import numpy as np
from campaign_clock import HERE, FIRST, SEEDS, SNRS, LABELS, PERIODS, PAIRED, SWEEP, LOW, tasks, fingerprint


def load():
    protocol = json.loads((HERE/'protocol.json').read_text())
    assert protocol['source_sha256']==fingerprint()
    assert protocol['tasks']==list(map(list,tasks()))
    records = list(map(json.loads,(HERE/'records.jsonl').read_text().splitlines()))
    assert [r['task'] for r in records]==protocol['tasks']
    groups = {key:[] for key in ('main','async','irregular','rate')}
    for r in records:
        group,seed,snr,parameter = r['task']
        assert (seed,snr)==(r['seed'],r['snr'])
        fs = r.get('fs',4)
        assert 0 <= r['truth'] <= 720*fs
        if group=='async':
            assert r['group']==parameter and 0 < r['offset'] < parameter
        if group in ('main','rate'):
            assert fs==parameter and 8<=r['period']<=48
            assert 0<=r['clock']<=720*fs
        for name,v in r.get('results',{}).items():
            assert 0<=v['k']<=720*fs and v['hit']==(v['k']==r['truth'])
            if group=='main':
                assert v['mae']==abs(v['k']-r['truth']) and 0<=v['acc']<=100
                assert np.isfinite(v['db']) and 0<=v['peak']<=720*fs
        if group=='main':
            assert list(r['results'])==list(LABELS)
            assert r['results']['Clock']['k']==r['clock']
            assert r['bare']['peak']==r['results']['MF']['k']
            if snr in LOW:
                assert all(0<=r[k]<=2880 for k in ('P4','P16'))
        groups[group].append(r)
    paired = {(r['seed'],r['snr']):r['truth'] for r in groups['main']}
    assert all(paired[r['seed'],r['snr']]==r['truth'] for r in groups['irregular'])
    return groups


def interval(values):
    values = np.asarray(values,float)
    rng = np.random.default_rng(20261214)
    sample = rng.choice(values,(10000,len(values))).mean(axis=1)
    return [float(values.mean()), *np.percentile(sample,[2.5,97.5]).tolist()]


def summarize(rows):
    seeds = sorted(set(r['seed'] for r in rows))
    assert len(rows)%len(seeds)==0
    cluster = {s:[] for s in seeds}
    for r in rows:
        cluster[r['seed']].append(r)
    assert len(set(map(len,cluster.values())))==1

    def estimate(series):
        return interval(np.mean(np.asarray(series).reshape(len(seeds),-1),axis=1))

    ordered = [r for values in cluster.values() for r in values]
    result = dict(n=len(rows),n_seeds=len(seeds),covered=sum(r['covered'] for r in rows))
    for name in rows[0]['results']:
        data = [r['results'][name] for r in ordered]
        hits = np.array([v['hit'] for v in data])
        errors = np.array([abs(v['k']-r['truth']) for v,r in zip(data,ordered)])
        metrics = dict(count=int(hits.sum()), hit=estimate(hits*100), mae=estimate(errors),
                       within_one=estimate(100*(errors<=1)),p95=float(np.percentile(errors,95)))
        if 'acc' in data[0]:
            metrics['acc'] = estimate([v['acc'] for v in data])
        if 'peak' in data[0]:
            metrics['peak_hit'] = estimate([100*(v['peak']==r['truth']) for v,r in zip(data,ordered)])
            metrics['median_db'] = float(np.median([v['db'] for v in data]))
        result[name] = metrics
    clock = 'Clock' if 'Clock' in result else 'clock'
    for name in rows[0]['results']:
        if name==clock:
            continue
        pairs = [(r['results'][clock],r['results'][name]) for r in ordered]
        delta = [int(c['hit'])-int(b['hit']) for c,b in pairs]
        result[name]['clock_minus_hit_pp'] = estimate(100*np.array(delta))
        result[name]['rescued'] = delta.count(1)
        result[name]['lost'] = delta.count(-1)
        result[name]['clock_minus_mae'] = estimate([
            abs(c['k']-r['truth'])-abs(b['k']-r['truth']) for (c,b),r in zip(pairs,ordered)])
    return result


def summary(groups):
    main = groups['main']
    sub = [r for r in main if r['seed']<FIRST+PAIRED and r['snr'] in LOW]
    out = dict(main=summarize(main),asynchronous=summarize(groups['async']),
               irregular=summarize(groups['irregular']),paired_fixed=summarize(sub))
    out['snr'] = {str(d):summarize([r for r in main if r['snr']==d]) for d in SNRS}
    out['period'] = {str(d):summarize([r for r in groups['async'] if r['group']==d]) for d in PERIODS}
    out['rate_hits'] = {str(f):[sum(r['clock']==r['truth'] for r in main+groups['rate']
                        if r['seed']<FIRST+SWEEP and r['fs']==f and r['snr']==d)
                        for d in LOW] for f in (2,4,6,8)}
    out['shortlist_hits'] = {k:[sum(r[k]==r['truth'] for r in main if r['snr']==d)
                                for d in LOW] for k in ('P4','P16','clock')}
    out['async_period_hits'] = sum(r['period']==r['group'] for r in groups['async'])
    out['fixed_aligned_hits'] = sum(r['aligned']==r['truth'] for r in sub)
    out['fixed_renewal_hits'] = sum(r['renewal']==r['truth'] for r in sub)
    out['sha256'] = {f:hashlib.sha256((HERE/f).read_bytes()).hexdigest()
                     for f in ('protocol.json','records.jsonl')}
    return out


if __name__=='__main__':
    groups = load()
    out = summary(groups)
    (HERE/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
