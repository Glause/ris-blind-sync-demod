"""Complete paired uncertainty and candidate-failure decomposition."""
import csv,gzip,json
import numpy as np
from ris_blind_sync.evaluation.metrics import summarize_records
from .run import OUT,P,write

def summarize(rows,reference):
    pairs=[dict(seed=r['seed'],snr=r['snr'],k_true=r['k_true'],k_math=q['k_est'],acc_math=q['accuracy'],k_cnn=r['k_est'],acc_cnn=r['accuracy']) for r,q in zip(rows,reference)]
    def convert(rs):
        s=summarize_records(rs);s['reference']=s.pop('math');s['candidate']=s.pop('cnn');s['bootstrap']['difference_direction']='candidate minus reference';return s
    return dict(pooled=convert(pairs),per_snr={str(s):convert([r for r in pairs if r['snr']==s]) for s in P['snrs']})

def main():
    assert (OUT/'test/summary.json').exists() and (OUT/'cnn_test/summary.json').exists()
    results={};recall=[];metrics=[]
    for phase in P['phase_conditions']:
        rows=[json.loads(s) for s in (OUT/f'test/{phase}.records.jsonl').read_text().splitlines()]
        for s in (OUT/f'test/{phase}.oracle.jsonl').read_text().splitlines():rows.append(json.loads(s))
        names=list(dict.fromkeys(r['method'] for r in rows));records={n:[r for r in rows if r['method']==n] for n in names}
        ref=records['samplewise__native_expp__raw'];results[phase]={}
        for name,rs in records.items():
            results[phase][name]=summarize(rs,ref)
        cnnfolder=OUT/'cnn_test'
        for path in cnnfolder.glob(phase+'__*.jsonl'):
            rs=[json.loads(s) for s in path.read_text().splitlines()];name=path.stem.split('__',1)[1]
            comparison=[dict(r,k_est=r['k_math'],accuracy=r['acc_math']) for r in rs]
            results[phase]['CNN__'+name]=summarize(rs,comparison)
        for name,s in results[phase].items():
            for snr,p in [('pooled',s['pooled']),*s['per_snr'].items()]:
                row=dict(phase=phase,method=name,snr=snr,n=p['n_records'],n_seed_clusters=p['n_independent_seeds'],**p['candidate'])
                row.pop('marginal_bootstrap')
                for key,v in p['candidate']['marginal_bootstrap'].items():
                    row[key+'_ci95_low'],row[key+'_ci95_high']=v['ci95'] or [None,None]
                    row[key+'_paired_delta']=p['paired_difference'][key]['mean_difference']
                    row[key+'_paired_ci95_low'],row[key+'_paired_ci95_high']=p['paired_difference'][key]['ci95'] or [None,None]
                row['common_hit_n']=p['common_exact_delay']['n'];row['common_hit_accuracy']=p['common_exact_delay']['cnn_accuracy_percent'];metrics.append(row)
        histories={}
        true_delays={(r['snr'],r['seed']):r['k_true'] for r in ref}
        with gzip.open(OUT/f'test/{phase}.trajectories.jsonl.gz','rt') as f:
            for line in f:
                r=json.loads(line)
                for h in r['history']:
                    h['truth']=true_delays[(r['snr'],r['seed'])]
                    histories.setdefault((r['method'],r['snr'],h['outer']),[]).append((r['seed'],h))
                    histories.setdefault((r['method'],'pooled',h['outer']),[]).append((r['seed'],h))
        for (method,snr,outer),hs in histories.items():
            row=dict(phase=phase,method=method,snr=snr,outer=outer,n=len(hs))
            seed_values=sorted({s for s,h in hs});seed=np.random.default_rng(1729).integers(0,len(seed_values),size=(10000,len(seed_values)))
            for key in ['true_in_gate','true_in_local','recall_top1','recall_top4','recall_top8','selected_hit']:
                a=np.array([np.mean([h[key] for s,h in hs if s==value]) for value in seed_values],float);ci=np.percentile(100*a[seed].mean(1),[2.5,97.5]);row[key+'_percent']=float(100*a.mean());row[key+'_ci95_low'],row[key+'_ci95_high']=ci.tolist()
            row['raw_delay_mae']=float(np.mean([abs(h['raw_delay']-h['truth']) for _,h in hs]))
            row['raw_delay_hit_percent']=float(100*np.mean([h['raw_delay']==h['truth'] for _,h in hs]))
            row['candidate_norm_min']=float(min(f['norm'] for _,h in hs for f in h['fits']))
            row['candidate_norm_max']=float(max(f['norm'] for _,h in hs for f in h['fits']))
            for scoring in P['scores']:row['shadow_'+scoring+'_hit_percent']=float(100*np.mean([h['shadow_winners'][scoring]==h['truth'] for _,h in hs]))
            row['generation_failure_n']=sum(not h['true_in_local'] for _,h in hs)
            row['screening_failure_n']=sum(h['true_in_local'] and not h['recall_top8'] for _,h in hs)
            row['ranking_failure_n']=sum(h['recall_top8'] and not h['selected_hit'] for _,h in hs)
            row['ranking_hit_given_top8']=float(100*sum(h['selected_hit'] for _,h in hs)/sum(h['recall_top8'] for _,h in hs)) if sum(h['recall_top8'] for _,h in hs) else None
            recall.append(row)
    write(OUT/'uncertainty.json',results)
    for filename,rows in [('all_metrics.csv',metrics),('candidate_recall.csv',recall)]:
        keys=list(dict.fromkeys(k for r in rows for k in r))
        with (OUT/filename).open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');w.writeheader();w.writerows(rows)
    write(OUT/'training_seed_variability.json',{phase:{family:{str(s):results[phase]['CNN__'+family+f'_init{s}']['pooled']['candidate']['modulation_accuracy_percent'] for s in [0,1,2]} for family in P['phase_conditions']} for phase in P['phase_conditions']})
    print('all paired confidence intervals, candidate recall and seed variability saved',flush=True)

if __name__=='__main__':main()
