"""Independent saved-output audit and replay of every locked blind receiver."""
from concurrent.futures import ProcessPoolExecutor
import gzip,json,multiprocessing as mp
import hashlib
from pathlib import Path
import subprocess
import numpy as np
from ris_blind_sync.solver.core import m_sign_init,hard_quantize,best_phase_acc
from .common import ROOT,HERE,OUT,P,data,sha,write_json
from .receiver import solve,demod

CONFIGS=None


def init(configs):
    global CONFIGS
    CONFIGS=configs


def replay(case):
    outputs={}
    for name,config in CONFIGS.items():
        r=solve(case['y'],case['x'],config,trace=False)
        outputs[name]=(r['k_est'],r['m_cont'],r['u'],r['phase_gradient_evaluations'],r['window_gradient_evaluations'])
    return outputs


def acc(m,truth):return best_phase_acc(hard_quantize(m),truth)[0]


def check_summary(summary,records,reps=10000):
    """Recompute means and percentile intervals with an independent direct array formula."""
    for snr in [None,*P['snrs']]:
        points=summary['pooled'] if snr is None else summary['per_snr'][str(snr)]
        for name,rows in records.items():
            rows=[r for r in rows if snr is None or r['snr']==snr]
            e=np.array([abs(r['k_est']-r['k_true']) for r in rows],float);h=e==0;a=np.array([r['accuracy_percent'] for r in rows])
            expected=[e.mean(),100*h.mean(),a.mean(),a[h].mean() if h.any() else None]
            for metric,value in zip(['delay_mae','hit_rate_percent','modulation_accuracy_percent','conditional_accuracy_percent'],expected):
                actual=points[name]['metrics'][metric]['mean']
                if value is None:assert actual is None
                else:np.testing.assert_allclose(actual,value,atol=1e-10)
    # Check all pooled paired accuracy intervals; clusters preserve all six SNRs.
    first=next(iter(records.values()));seeds=sorted({r['seed'] for r in first})
    weights=np.random.default_rng(P['bootstrap']['seed']).multinomial(len(seeds),np.ones(len(seeds))/len(seeds),size=reps)/len(seeds)
    for name,rows in records.items():
        ref=records[summary['pooled'][name]['reference']]
        delta=np.array([np.mean([r['accuracy_percent']-q['accuracy_percent'] for r,q in zip(rows,ref) if r['seed']==s]) for s in seeds])
        expected=np.percentile(weights@delta,[2.5,97.5])
        np.testing.assert_allclose(expected,summary['pooled'][name]['paired']['modulation_accuracy_percent']['ci95'],atol=1e-9)


def main():
    lock=json.loads((OUT/'validation_lock.json').read_text())
    assert sha(HERE/'protocol.json')==lock['protocol_sha256']
    for name,digest in lock['code_sha256'].items():assert sha(HERE/name)==digest,name
    for name,digest in lock['validation_sha256'].items():assert sha(OUT/name)==digest,name
    changed=subprocess.check_output(['git','diff','--name-only','e70b3c3','--'],cwd=ROOT,text=True).splitlines()
    assert all(p.startswith(('research/w_expp_v2/','results/w_expp_v2/')) for p in changed),changed
    old=json.loads((ROOT/'results/expp_diagnostics_20261113/artifact_inventory.json').read_text())
    for name,info in old['files'].items():assert sha(ROOT/'results/expp_diagnostics_20261113'/name)==info['sha256'],name
    original=json.loads((ROOT/'results/expp_diagnostics_20261113/default_snapshot.json').read_text())
    for name,digest in original['files'].items():assert sha(ROOT/name)==digest,name
    for name,digest in json.loads((OUT/'sanity.json').read_text())['references'].items():assert sha(ROOT/'research/references'/name)==digest
    cases=data('test');val=data('validation');assert len(cases)==1200 and len(val)==180
    assert not {c['seed'] for c in cases}&{c['seed'] for c in val}
    legacy_mc=json.loads((ROOT/'sandbox/results/exp_c_large_mc.json').read_text())
    legacy_mc_end=legacy_mc['seed_start']+legacy_mc['n_samples']-1
    assert min(c['seed'] for c in cases)>max(30049,22399,10198,legacy_mc_end)
    assert min(c['seed'] for c in val)>max(30049,22399,10198,legacy_mc_end)
    from ris_blind_sync import SimulationConfig,generate_synthetic_case
    for c in cases+val:
        digest=hashlib.sha256(c['y'].tobytes()+c['x'].tobytes()+c['truth'].tobytes()).hexdigest()
        assert digest==c['sample_sha256']
        regenerated=generate_synthetic_case(SimulationConfig(seed=c['seed'],snr_db=c['snr']))
        np.testing.assert_array_equal(c['y'],regenerated['y'])
        np.testing.assert_array_equal(c['truth'],regenerated['m_true'])
    oracle=[json.loads(x) for x in (OUT/'oracle_test/records.jsonl').read_text().splitlines()]
    with np.load(OUT/'oracle_test/modulation.npz') as z:om=z['m_cont']
    for i,c in enumerate(cases):assert acc(om[i],c['truth'])==oracle[i]['accuracy_percent']
    check_summary(json.loads((OUT/'oracle_test/summary.json').read_text()),{'common_oracle':oracle})
    wsummary=json.loads((OUT/'window_test/summary.json').read_text());window_count=0;phase_cache={};correlation_cache={}
    for mode in ['known','estimated']:
        records={}
        for name,config in wsummary['configs'].items():
            rows=[json.loads(s) for s in (OUT/f'window_test/{mode}__{name}.jsonl').read_text().splitlines()]
            with np.load(OUT/f'window_test/{mode}__{name}.iterates.npz') as z:us=z['u'];mods=z['m_cont']
            assert len(rows)==1200
            for i,(c,row,u,m) in enumerate(zip(cases,rows,us,mods)):
                assert row['sample_sha256']==c['sample_sha256'];assert u.min()>=0
                np.testing.assert_allclose(u.sum(),1,atol=1e-10);assert row['k_est']==u.argmax()
                row_support=np.convolve(u,np.ones(len(c['x'])))
                normalized_h=1+(row_support@row_support)/len(c['x'])-2*(u@u)
                np.testing.assert_allclose(row['structured_penalty'],normalized_h,atol=1e-8)
                assert acc(m,c['truth'])==row['accuracy_percent']
                key=(i,row['k_est'])
                if key not in phase_cache:phase_cache[key]=demod(c['y'],c['x'],row['k_est'])[0]
                np.testing.assert_array_equal(m,phase_cache[key])
                supplied=c['truth'] if mode=='known' else m_sign_init(c['y'][row['k_coarse']:row['k_coarse']+len(c['x'])],c['x'])
                # Independent direct correlations (no research correlation helper).
                from numpy.lib.stride_tricks import sliding_window_view
                if (mode,i) not in correlation_cache:
                    correlation_cache[(mode,i)]=np.einsum('km,m->k',sliding_window_view(c['y'],len(c['x'])),np.conj(c['x']*supplied),optimize=False)
                v=correlation_cache[(mode,i)]
                exact=int(np.argmax(abs(v)**2));assert row['k_exact']==exact
                scale=max(float(max(abs(v)**2)),1e-30)
                np.testing.assert_allclose(row['final_data_objective'],-abs(v@u)**2/scale,atol=1e-10)
                assert row['global_data_gap']>=-1e-9
                if config['kind']=='direct':assert row['k_est']==exact
                assert abs(row['mass_at_true']-u[c['k_true']])<1e-12
                window_count+=1
            records[name]=rows
        check_summary(wsummary[mode],records)
    bsummary=json.loads((OUT/'blind_test/summary.json').read_text());records={};iterates={}
    for name in bsummary['configs']:
        records[name]=[json.loads(s) for s in (OUT/f'blind_test/{name}.jsonl').read_text().splitlines()]
        with np.load(OUT/f'blind_test/{name}.iterates.npz') as z:iterates[name]={k:z[k] for k in ['u','m_cont']}
    blind_count=0
    with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn'),initializer=init,initargs=(bsummary['configs'],)) as pool:
        for i,outputs in enumerate(pool.map(replay,cases,chunksize=1)):
            for name,(k,m,u,pc,wc) in outputs.items():
                row=records[name][i];assert k==row['k_est'];assert pc==row['phase_gradient_evaluations'];assert wc==row['window_gradient_evaluations']
                np.testing.assert_array_equal(m,iterates[name]['m_cont'][i]);np.testing.assert_array_equal(u,iterates[name]['u'][i])
                assert acc(m,cases[i]['truth'])==row['accuracy_percent'];blind_count+=1
            if (i+1)%100==0:print('independent full blind replay',i+1,'/1200',flush=True)
    check_summary(bsummary,records)
    stages=0
    for mode in ['window','blind']:
        with gzip.open(OUT/f'{mode}_test/trajectories.jsonl.gz','rt') as f:
            for line in f:
                h=json.loads(line)['history']
                entries=h if mode=='window' else [s for outer in h for s in outer['stages']]
                for r in entries:
                    assert r['objective']<=r['objective_before']+1e-9*max(1,abs(r['objective_before']))
                    stages+=1
    memory=json.loads((OUT/'serial_benchmark/memory_allocations.json').read_text());assert len(memory['records'])==36
    write_json(OUT/'verification.json',dict(passed=True,old_artifacts_hashed=len(old['files']),protected_original_files=len(original['files']),
        fresh_matched_test_records=1200,oracle_outputs=1200,window_outputs_checked=window_count,
        complete_blind_outputs_bitwise_replayed=blind_count,fixed_stage_descent_entries=stages,
        pooled_paired_accuracy_intervals_recomputed=True,core_code_and_validation_lock_intact=True,
        no_default_or_manuscript_changes=True,test_and_validation_seeds_disjoint=True))
    print('all independent verifications passed',flush=True)


if __name__=='__main__':main()
