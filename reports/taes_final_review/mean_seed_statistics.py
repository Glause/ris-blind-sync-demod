"""Average across fixed CNN seeds without treating them as independent records."""
import json
import numpy as np
from .run import OUT,P,write

def main():
    output={}
    for phase in P['phase_conditions']:
        output[phase]={}
        for family in P['phase_conditions']:
            runs=[[json.loads(s) for s in (OUT/f'cnn_test/{phase}__{family}_init{seed}.jsonl').read_text().splitlines()] for seed in [0,1,2]]
            output[phase][family]={}
            for snr in [None,*P['snrs']]:
                rs=[[r for r in run if snr is None or r['snr']==snr] for run in runs];seeds=sorted({r['seed'] for r in rs[0]});idx={s:i for i,s in enumerate(seeds)}
                indices=np.random.default_rng(1729).integers(0,len(seeds),size=(10000,len(seeds)))
                points=[];boots=[]
                for rows in rs:
                    units=np.zeros((len(seeds),5))
                    for r in rows:
                        e=abs(r['k_est']-r['k_true']);hit=int(e==0);units[idx[r['seed']]]+=[1,e,hit,r['accuracy'],hit*r['accuracy']]
                    def estimates(a):
                        n,e,h,acc,ha=np.moveaxis(a,-1,0);return np.stack([e/n,100*h/n,acc/n,np.divide(ha,h,out=np.full_like(ha,np.nan),where=h>0)],axis=-1)
                    points.append(estimates(units.sum(0)));boots.append(estimates(units[indices].sum(1)))
                p=np.stack(points);b=np.stack(boots);result={}
                for j,metric in enumerate(['delay_mae','hit_rate_percent','modulation_accuracy_percent','conditional_accuracy_percent']):
                    vals=b[:,:,j].mean(0);finite=vals[np.isfinite(vals)]
                    result[metric]=dict(mean=float(p[:,j].mean()),training_seed_std=float(p[:,j].std(ddof=1)),training_seed_values=p[:,j].tolist(),
                        fixed_network_record_ci95=np.percentile(finite,[2.5,97.5]).tolist() if len(finite) else None)
                output[phase][family]['pooled' if snr is None else str(snr)]=result
    write(OUT/'cnn_seed_mean_statistics.json',dict(scope='Equal-weight average of three separately evaluated networks; not a prediction ensemble. Test CI resamples common seed clusters holding networks fixed; training SD is separate. Conditional ratios are computed for each network before averaging.',conditions=output))

if __name__=='__main__':main()
