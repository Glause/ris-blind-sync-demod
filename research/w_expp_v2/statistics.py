"""Paired seed-cluster bootstrap, including conditional and common-hit ratios."""
import numpy as np
from .common import P


def interval(values):
    values=values[np.isfinite(values)]
    return [float(x) for x in np.percentile(values,[2.5,97.5])] if len(values) else None


def ratio(a,b):
    return np.divide(a,b,out=np.full(np.broadcast_shapes(a.shape,b.shape),np.nan),where=b>0)


def summarize(records,references,replicates=None):
    names=list(records);first=records[names[0]];out={'per_snr':{},'pooled':{}}
    for name in names:
        assert [(r['snr'],r['seed'],r['sample_sha256']) for r in records[name]]==[(r['snr'],r['seed'],r['sample_sha256']) for r in first]
    for snr in [None,*P['snrs']]:
        indices=[i for i,r in enumerate(first) if snr is None or r['snr']==snr]
        seeds=sorted({first[i]['seed'] for i in indices})
        groups=[[i for i in indices if first[i]['seed']==seed] for seed in seeds]
        error=np.asarray([[abs(r['k_est']-r['k_true']) for r in records[name]] for name in names]).T
        acc=np.asarray([[r['accuracy_percent'] for r in records[name]] for name in names]).T
        hit=(error==0).astype(float)
        refcols=np.array([names.index(references[name]) for name in names])
        common=hit*hit[:,refcols]
        quantities=[error,100*hit,acc,acc*hit,hit,acc*common,acc[:,refcols]*common,common]
        cluster=[np.stack([a[g].mean(0) for g in groups]) for a in quantities]
        weights=np.random.default_rng(P['bootstrap']['seed']).multinomial(len(seeds),np.ones(len(seeds))/len(seeds),size=replicates or P['bootstrap']['replicates'])/len(seeds)
        boots=[weights@a for a in cluster]
        points=[a.mean(0) for a in cluster]
        metrics=dict(delay_mae=(points[0],boots[0]),hit_rate_percent=(points[1],boots[1]),
            modulation_accuracy_percent=(points[2],boots[2]),
            conditional_accuracy_percent=(ratio(points[3],points[4]),ratio(boots[3],boots[4])))
        group={}
        for col,name in enumerate(names):
            row=dict(n_records=len(indices),n_seed_clusters=len(seeds),reference=references[name],metrics={},paired={})
            for metric,(point,boot) in metrics.items():
                row['metrics'][metric]=dict(mean=float(point[col]) if np.isfinite(point[col]) else None,ci95=interval(boot[:,col]))
                delta=point[col]-point[refcols[col]]
                row['paired'][metric]=dict(delta=float(delta) if np.isfinite(delta) else None,
                    ci95=interval(boot[:,col]-boot[:,refcols[col]]))
            n_common=int(common[indices,col].sum())
            diff=ratio(points[5]-points[6],points[7]);bdiff=ratio(boots[5]-boots[6],boots[7])
            row['paired_common_hit_accuracy']=dict(n=n_common,delta=float(diff[col]) if n_common else None,ci95=interval(bdiff[:,col]))
            sub=[records[name][i] for i in indices]
            row['n_exact_delay']=int(hit[indices,col].sum())
            row['resources']={key:dict(mean=float(np.mean([r[key] for r in sub])),
                p50=float(np.percentile([r[key] for r in sub],50)),p95=float(np.percentile([r[key] for r in sub],95)))
                for key in ['runtime_seconds','process_peak_rss_kib','window_gradient_evaluations','phase_gradient_evaluations','explicit_workspace_bound_bytes'] if all(key in r for r in sub)}
            group[name]=row
        if snr is None:out['pooled']=group
        else:out['per_snr'][str(snr)]=group
    out['bootstrap']=P['bootstrap']|dict(replicates=replicates or P['bootstrap']['replicates'])
    return out
