"""Paired cluster bootstrap, seed-nested summaries, Holm co-primary family."""
import csv,json,math
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from .campaign_support import write,SNRS,verify_code,sha


def nullable(v):
    if isinstance(v,dict):return {k:nullable(x) for k,x in v.items()}
    if isinstance(v,list):return [nullable(x) for x in v]
    if isinstance(v,(float,np.floating)):return float(v) if np.isfinite(v) else None
    if isinstance(v,np.integer):return int(v)
    return v


def vector(runs,proposed):
    n=len(runs);a=np.array([r['accuracy'] for r in runs]);h=np.array([r['hit'] for r in runs]);valid=np.array([r.get('feasible_output',True) for r in runs],float)
    e=np.array([abs(r['delay_error']) if r['delay_error'] is not None else 0. for r in runs]);common=h*proposed['hit']
    obj=np.array([r['objective'] if r.get('objective') is not None else 0. for r in runs]);oj=np.array([r.get('objective') is not None for r in runs],float)
    return np.array([h.mean()*100,a.mean(),e.mean(),valid.mean(),np.mean(a*h),h.mean(),np.mean(a*common),common.mean(),np.mean(proposed['accuracy']*common),obj.mean(),oj.mean()])


def derived(z):
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.stack([z[...,0],z[...,1],z[...,2]/z[...,3],z[...,4]/z[...,5],z[...,6]/z[...,7],z[...,8]/z[...,7]],axis=-1)


NAMES=['Hit_percent','Modulation_Accuracy','Delay_MAE','Own_hit_accuracy','Common_hit_accuracy','Common_hit_Proposed_accuracy']


def bootstrap_summary(records,proposed,B=10000,seed=1729):
    # Cluster is a record seed: retain all SNR rows and all optimizer runs within it.
    clusters=defaultdict(list);flat=[]
    for key,runs in records.items():clusters[key[1]].append(vector(runs,proposed[key]));flat.extend(runs)
    ids=sorted(clusters);X=np.array([np.mean(clusters[s],axis=0) for s in ids])
    rng=np.random.default_rng(seed);weights=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=B)/len(ids)
    estimate=derived(X.mean(axis=0));draws=derived(weights@X)
    out={}
    for j,name in enumerate(NAMES):
        valid=draws[:,j][np.isfinite(draws[:,j])]
        out[name]={'estimate':estimate[j],'CI95':np.quantile(valid,[.025,.975]).tolist() if len(valid) else [None,None],'undefined_bootstrap_replicates':B-len(valid)}
    errors=[abs(r['delay_error']) for r in flat if r['delay_error'] is not None]
    seconds=np.array([r['seconds'] for r in flat]);cover=[r['coverage'] for r in flat if r.get('coverage') is not None]
    mem=[r['sampled_peak_RSS_bytes'] for r in flat if 'sampled_peak_RSS_bytes' in r];inc=[r['sampled_increment_bytes'] for r in flat if 'sampled_increment_bytes' in r]
    return nullable(out|dict(record_seed_clusters=len(ids),signal_observations=len(records),optimizer_or_network_runs=len(flat),
        own_hit_denominator_runs=sum(r['hit'] for r in flat),common_hit_denominator_runs=sum(r['hit']*proposed[key]['hit'] for key,runs in records.items() for r in runs),
        feasible_runs=len(errors),status_counts=dict(Counter(r['status'] for r in flat)),
        mean_discrete_objective=float(np.mean([r['objective'] for r in flat if r.get('objective') is not None])) if any(r.get('objective') is not None for r in flat) else None,
        Runtime_mean_ms=float(seconds.mean()*1000),Runtime_P50_ms=float(np.median(seconds)*1000),Runtime_P95_ms=float(np.quantile(seconds,.95)*1000),
        sampled_peak_RSS_mean_MiB=float(np.mean(mem)/2**20) if mem else None,sampled_increment_mean_MiB=float(np.mean(inc)/2**20) if inc else None,
        mean_scan_coverage=float(np.mean(cover)) if cover else None,
        incomplete_scans=sum(not r.get('complete_scan',True) for r in flat),
        mean_work={k:float(np.mean([r.get('work',{}).get(k,0) for r in flat])) for k in set(k for r in flat for k in r.get('work',{}))},
        optimizer_seed_accuracy_SD_mean=float(np.mean([np.std([r['accuracy'] for r in v],ddof=1) if len(v)>1 else 0 for v in records.values()])))),X,draws


def holm(pvalues):
    order=np.argsort(pvalues);out=np.empty(len(order));last=0.
    for j,i in enumerate(order):last=max(last,(len(order)-j)*pvalues[i]);out[i]=min(1.,last)
    return out


def analyse(folder,lock):
    verify_code(lock);folder=Path(folder);output=folder/'analysis';output.mkdir(exist_ok=False)
    groups=defaultdict(dict);proposed={};recall=[];failure_cases=[];rows_csv=[]
    for phase in lock['phases']:
        for snr in SNRS:
            for seed in lock['test_seeds']:
                key=(snr,seed);p=folder/'base'/f'{phase}_{snr}_{seed}.json'
                d=json.loads(p.read_text());assert d['lock_id']==lock['lock_id'];main=next(r for r in d['rows'] if r['method']=='Proposed');proposed[(phase,snr,seed)]=main
                for r in d['rows']:
                    groups[(phase,r['method'],'natural')][key]=[r]
                    if r['method'].startswith('CNN:'):
                        family=r['method'].split(':')[1];groups[(phase,'CNN-mean:'+family,'natural')].setdefault(key,[]).append(r)
                for r in d['recall']:recall.append(dict(phase=phase,snr=snr,seed=seed,**{k:v for k,v in r.items() if k!='stage'}))
                d=json.loads((folder/'independent'/f'{phase}_{snr}_{seed}.json').read_text());assert d['lock_id']==lock['lock_id']
                for r in d['rows']:
                    groups[(phase,r['method'],r['budget'])].setdefault(key,[]).append(r)
                    failure_cases.append(dict(phase=phase,snr=snr,seed=seed,method=r['method'],budget=r['budget'],optimizer_seed=r['optimizer_seed'],
                        main_accuracy=main['accuracy'],baseline_accuracy=r['accuracy'],main_hit=main['hit'],baseline_hit=r['hit'],
                        status=r['status'],coverage=r.get('coverage'),Proposed_worse_accuracy=main['accuracy']<r['accuracy']))
    summaries={};primary=[]
    for (phase,method,budget),records in groups.items():
        ref={(snr,seed):proposed[(phase,snr,seed)] for snr,seed in records}
        for cohort in ['pooled']+SNRS:
            subset={k:v for k,v in records.items() if cohort=='pooled' or k[0]==cohort}
            s,_,_=bootstrap_summary(subset,ref)
            name=f'{phase}|{method}|{budget}|{cohort}';summaries[name]=s
            rows_csv.append(dict(phase=phase,method=method,budget=budget,SNR=cohort,n=s['signal_observations'],
                **{k:s[k]['estimate'] for k in NAMES},**{k:v for k,v in s.items() if k in ['Runtime_mean_ms','Runtime_P50_ms','Runtime_P95_ms','sampled_peak_RSS_mean_MiB','sampled_increment_mean_MiB','mean_scan_coverage','incomplete_scans','mean_discrete_objective','feasible_runs','own_hit_denominator_runs','common_hit_denominator_runs']}))
        if method in ['GA','AM-DP'] and budget=='natural':
            cluster=defaultdict(list)
            for (snr,seed),runs in records.items():
                prop=proposed[(phase,snr,seed)];cluster[seed].append([prop['hit']*100-np.mean([r['hit'] for r in runs])*100,prop['accuracy']-np.mean([r['accuracy'] for r in runs])])
            X=np.array([np.mean(v,axis=0) for v in cluster.values()]);n=len(X);rng=np.random.default_rng(1729)
            W=rng.multinomial(n,np.full(n,1/n),size=10000)/n;estimate=X.mean(axis=0);draws=W@X
            for j,endpoint in enumerate(['hit','accuracy']):
                p=(1+np.sum(abs(draws[:,j]-estimate[j])>=abs(estimate[j])))/10001
                primary.append(dict(phase=phase,baseline=method,endpoint=endpoint,n_clusters=n,
                    Proposed_minus_baseline_pp=float(estimate[j]),CI95=np.quantile(draws[:,j],[.025,.975]).tolist(),
                    Bonferroni_family_CI=np.quantile(draws[:,j],[.003125,.996875]).tolist(),p_uncorrected=float(p)))
    assert len(primary)==8
    for r,p in zip(primary,holm([r['p_uncorrected'] for r in primary])):r['p_Holm']=float(p);r['reject_FWER_0_05']=bool(p<.05)
    # Matched natural-scan cohort is kept separate from the full-sample table.
    matched={}
    natural_seeds=set(lock['natural_am_seeds'])&set(lock['natural_expp_seeds'])
    for phase in lock['phases']:
        for method in ['Proposed','GA','AM-DP','Full-delay EXPP-I']:
            records={k:v for k,v in groups[(phase,method,'natural')].items() if k[1] in natural_seeds}
            ref={k:proposed[(phase,*k)] for k in records}
            for cohort in ['pooled']+SNRS:
                s,_,_=bootstrap_summary({k:v for k,v in records.items() if cohort=='pooled' or k[0]==cohort},ref)
                matched[f'{phase}|{method}|{cohort}']=s
    write(output/'summary.json',summaries);write(output/'matched_natural_scan_cohort.json',matched);write(output/'primary_tests.json',primary)
    stability=[]
    for phase in lock['phases']:
        for family in ['positive_real','uniform_phase']:
            for cohort in ['pooled']+SNRS:
                values=[summaries[f'{phase}|CNN:{family}:{s}|natural|{cohort}']['Modulation_Accuracy']['estimate'] for s in range(3)]
                stability.append(dict(phase=phase,family=family,snr=cohort,training_seed_accuracies=values,mean_accuracy=float(np.mean(values)),training_seed_SD=float(np.std(values,ddof=1)),n_training_initializations=3))
    write(output/'cnn_training_stability.json',stability)
    for name,records in [('all_summary.csv',rows_csv),('failure_cases.csv',failure_cases),('candidate_recall_records.csv',recall)]:
        fields=sorted({k for r in records for k in r})
        with (output/name).open('x') as f:
            w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(records)
    recall_summary=[]
    for phase in lock['phases']:
        for snr in ['pooled']+SNRS:
            for roundno in [1,2,3]:
                rs=[r for r in recall if r['phase']==phase and (snr=='pooled' or r['snr']==snr) and r['round']==roundno]
                recall_summary.append(dict(phase=phase,snr=snr,round=roundno,n=len(rs),
                    **{k:float(np.mean([r[k] for r in rs])*100) for k in ['true_in_local','top1','top4','top8','selected_hit']},
                    generation_failures=sum(not r['true_in_local'] for r in rs),screening_failures=sum(r['true_in_local'] and not r['top8'] for r in rs),ranking_failures=sum(r['top8'] and not r['selected_hit'] for r in rs)))
    write(output/'candidate_recall_failure.json',recall_summary)
    # Full output completeness and data identity are audited, not inferred from plots.
    manifest=json.loads((folder/'input_manifest.json').read_text());assert len(manifest['records'])==2400
    for r in manifest['records']:assert sha(folder/r['file'])==r['sha256']
    write(output/'audit.json',dict(signals=2400,base_records=2400,independent_records=2400,summary_rows=len(rows_csv),
        preplanned_primary_tests=8,bootstrap_replicates=10000,cluster_seed=1729,all_input_hashes_verified=True,
        conditional_accuracy='method-own denominator or paired common-hit denominator; undefined replicates retained as counts',
        inference='paired null-centred cluster bootstrap, not an exact randomization test; Holm family across 8 tests',
        memory='10ms sampled process RSS includes imports/models; may miss short peaks; increment is descriptive, not isolated allocator peak',
        missing_outputs='failure-inclusive hit/accuracy; MAE and objective feasible-only with denominators',
        training_walltime='historical checkpoint logs lack training wall-clock; unavailable, not zero; no retraining'))
    from .campaign_plots import plot_all
    plot_all(folder,lock,summaries,matched,recall_summary)
    make_report(folder,lock,summaries,matched,primary,recall_summary)


def make_report(folder,lock,summary,matched,primary,recall):
    output=Path(folder)/'analysis';lines=['# TAES independent baseline campaign report','',f"Locked ID: `{lock['lock_id']}`. Paper and historical outputs were not modified.",'',
        'All signal seeds, configurations, code hashes and checkpoint identities were committed before test generation. Optimizer seeds 0–4 are averaged within each signal, not selected by accuracy. Oracle and fixed-window NLP are diagnostic groups.',
        '', '## Full-cohort natural-completion results','', '| Phase | Method | n | Hit % | Accuracy % | MAE | Mean ms |','|---|---|---:|---:|---:|---:|---:|']
    for phase in lock['phases']:
        for method in ['Proposed','GA','MF','STCI-only','STCI+LS','CNN-mean:positive_real','CNN-mean:uniform_phase','Oracle']:
            r=summary[f'{phase}|{method}|natural|pooled'];lines.append(f"|{phase}|{method}|{r['signal_observations']}|{r['Hit_percent']['estimate']:.3f}|{r['Modulation_Accuracy']['estimate']:.3f}|{r['Delay_MAE']['estimate']}|{r['Runtime_mean_ms']:.2f}|")
    lines+=['','## Matched natural-scan subset (never mixed with full cohort)','', '| Phase | Method | n | Hit % | Accuracy % | Coverage |','|---|---|---:|---:|---:|---:|']
    for phase in lock['phases']:
        for method in ['Proposed','GA','AM-DP','Full-delay EXPP-I']:
            r=matched[f'{phase}|{method}|pooled'];lines.append(f"|{phase}|{method}|{r['signal_observations']}|{r['Hit_percent']['estimate']:.3f}|{r['Modulation_Accuracy']['estimate']:.3f}|{r['mean_scan_coverage']}|")
    lines+=['','## Statistics and limitations','',
        'See primary_tests.json for eight prespecified pooled co-primary comparisons, Holm adjusted p-values, pointwise 95% intervals and conservative 99.375% family intervals. Per-SNR intervals are descriptive, not multiplicity-adjusted.',
        'All ablation tables, own/common-hit denominators, runtime P50/P95, memory, status counts and coverage appear in all_summary.csv and summary.json. Candidate failures and all record IDs are retained, including cases where Proposed is worse.',
        'Low/medium/high runs are separate billed runs. Scans interrupted by cooperative deadlines remain budget outputs with visited count and coverage. Natural results are algorithm-defined completion, not joint global certificates.',
        'Trust-constr is an inner-solver control and its local/nonconverged/infeasible stage results are retained. It is excluded from blind-receiver main tables. IPOPT is optional unavailable.',
        'All timing is CPU single-thread pinned execution; multi-worker resource contention and memory sampling affect wall clock. JIT and checkpoint warmup are excluded from per-record latency but recorded per worker. No speed conclusion is inferred solely from implementation differences.',
        'Sampled process RSS includes loaded libraries and six CNNs in base workers; it is not isolated solver allocator memory. Both absolute RSS and sampled increments are reported. Short-lived allocation peaks can be missed.',
        'Historical training records/epochs/device and checkpoint hashes are retained. Original logs do not provide training wall time, which is reported unavailable rather than concealed or invented.',
        'The qualitative case was fixed on validation (seed 120000, -2 dB), not selected from successful test cases. No test-dependent model family, SNR gate, seed interval or winner was selected.',
        '', 'This report is for author review. It does not authorize rewriting paper claims. Scientific Agent Skills methodology attribution: Kassis, Agarwal, He, Patel, Brueckner (2026), https://arxiv.org/abs/2609.00065 ; not added to manuscript bibliography.']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
