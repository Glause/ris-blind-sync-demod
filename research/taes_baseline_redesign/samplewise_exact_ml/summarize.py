"""Post-execution descriptive resource summaries and reconstruction audits only."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from .profile import ROOT,REPORT,sha,write
from .solver import Q


def stats(values):
    return dict(mean=float(np.mean(values)),P50=float(np.median(values)),P95=float(np.quantile(values,.95)))


def main():
    folder=REPORT/'stage_b';done=json.loads((folder/'completion.json').read_text());assert done['jobs']==84
    lock=json.loads((folder/'source_lock.json').read_text());assert all(sha(ROOT/p)==h for p,h in lock.items())
    manifest=json.loads((folder/'input_manifest.json').read_text());identity={r['tag']:r for r in manifest['records']}
    groups=defaultdict(list);records=[];replays={};errors=dict(gain=0.,RSS=0.);complex_scans=positive_scans=0
    input_arrays={}
    for tag,case in identity.items():
        path=folder/'inputs'/f'{tag}.npz';assert sha(path)==case['input_sha256']
        with np.load(path) as z:input_arrays[tag]=(z['y'],z['x'])
    for p in sorted((folder/'runs').glob('*.json')):
        r=json.loads(p.read_text());case=identity[r['tag']];y,x=input_arrays[r['tag']]
        with np.load(p.with_suffix('.npz')) as z:
            hard=z['hard'];assert np.isin(hard,Q).all();k=r['delay'];g=complex(*r['gain'])
            correlation=np.vdot(x*hard,y[k:k+len(x)]);refgain=correlation/np.vdot(x,x).real
            if r['method']=='Exact positive':refgain=max(0.,refgain.real)
            residual=y.copy();residual[k:k+len(x)]-=g*x*hard
            errors['gain']=max(errors['gain'],float(abs(g-refgain)))
            errors['RSS']=max(errors['RSS'],float(abs(np.vdot(residual,residual).real-r['data_residual_squared'])))
            assert abs(g-refgain)<1e-10
            key=(r['tag'],r['method'])
            deterministic={s:z[s].copy() for s in z.files if s not in ['window_seconds','trajectory']}
            if key in replays:
                old_k,old=replays[key];assert old_k==k
                for name,array in deterministic.items():np.testing.assert_array_equal(old[name],array)
            else:replays[key]=(k,deterministic)
        if r['method']!='Proposed':
            assert r['complete_scan'] and r['work']['visited_delays']==case['L'] and r['work']['coverage']==1
        if r['method']=='Exact complex':
            assert r['work']['phase_sweep_calls']==case['L'];complex_scans+=case['L']
        if r['method']=='Exact positive':
            assert r['work']['closed_form_calls']==case['L'] and r['work']['phase_sweep_calls']==0;positive_scans+=case['L']
        groups[(case['M'],case['phase'],r['method'])].append(r)
        records.append(r)
    assert len(records)==84
    for tag in identity:
        exact=[r for r in records if r['tag']==tag and r['method']=='Exact complex']
        for r in records:
            if r['tag']==tag and r['method'] in ['Proposed','Full-delay EXPP-I']:
                assert exact[0]['data_residual_squared']<=r['data_residual_squared']+1e-8
    table=[]
    for (m,phase,method),rs in sorted(groups.items()):
        row=dict(M=m,phase=phase,method=method,n_record_seeds=2,n_runs=len(rs))
        for label,values in [
            ('total_ms',[r['seconds']*1000 for r in rs]),
            ('sampled_peak_RSS_MiB',[r['sampled_peak_RSS_bytes']/2**20 for r in rs]),
            ('sampled_increment_MiB',[r['sampled_increment_bytes']/2**20 for r in rs]),
            ('process_highwater_MiB',[r['process_high_water_RSS_bytes']/2**20 for r in rs]),
            ('setup_warmup_ms',[r['worker_setup_and_independent_warmup_seconds']*1000 for r in rs])]:
            row.update({label+'_'+k:v for k,v in stats(values).items()})
        if method.startswith('Exact'):
            for name in ['correlation_seconds','inner_solve_seconds']:
                row.update({name+'_'+k+'_ms':v*1000 for k,v in stats([r['timing'][name] for r in rs]).items()})
        row['mean_alpha6_hard_objective']=float(np.mean([r['alpha6_hard_refit_objective'] for r in rs]))
        row['mean_data_RSS']=float(np.mean([r['data_residual_squared'] for r in rs]))
        row['all_full_scans']=all(r['complete_scan'] for r in rs) if method!='Proposed' else None
        table.append(row)
    write(folder/'summary.json',table)
    with (folder/'summary.csv').open('x') as f:
        writer=csv.DictWriter(f,fieldnames=sorted({k for r in table for k in r}),lineterminator='\n');writer.writeheader();writer.writerows(table)
    write(folder/'audit.json',dict(status='PASS',jobs=84,all_input_hashes_verified=True,all_hard_states_feasible=True,
        exact_complex_sweep_calls=complex_scans,positive_closed_form_calls=positive_scans,
        all_planned_full_scans_complete=True,deterministic_replays=28,source_lock_verified=True,
        reconstructed_max_errors=errors,complex_global_data_fit_not_worse_than_alpha6_returned_sequences=True,
        note='Data-fit dominance is for alpha0 free complex gain only; not a recovery-accuracy or alpha6-optimality bound.'))
    lines=['# Validation-only resource table','',
        'Each row: two validation record seeds, three fresh-process repeats each; empirical percentiles only. Not six independent signals or a formal test. Timing excludes interpreter/import/input and I/O; disclosed setup/algebra warmup separate.',
        '', '| M | Physical phase | Method | Mean/P50/P95 ms | Corr mean ms | Inner mean ms | Sampled peak mean/P95 MiB | Increment mean MiB |',
        '|---|---|---|---|---|---|---|---|']
    for r in table:
        corr=f"{r['correlation_seconds_mean_ms']:.3f}" if 'correlation_seconds_mean_ms' in r else 'N/A'
        inner=f"{r['inner_solve_seconds_mean_ms']:.2f}" if 'inner_solve_seconds_mean_ms' in r else 'N/A'
        lines.append(f"|{r['M']}|{r['phase']}|{r['method']}|{r['total_ms_mean']:.2f}/{r['total_ms_P50']:.2f}/{r['total_ms_P95']:.2f}|{corr}|{inner}|{r['sampled_peak_RSS_MiB_mean']:.2f}/{r['sampled_peak_RSS_MiB_P95']:.2f}|{r['sampled_increment_MiB_mean']:.2f}|")
    (folder/'RESOURCE_TABLE.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(groups=len(table),jobs=len(records),errors=errors,sweep_calls=complex_scans),indent=2))


if __name__=='__main__':main()
