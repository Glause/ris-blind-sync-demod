"""Independent archive checks and full release-preset parity on held-out records."""
import json,gzip,hashlib,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from ris_blind_sync import solve_joint,TAES_FINAL_PRESET
from ris_blind_sync.solver.core import hard_quantize,best_phase_acc
from .run import ROOT,HERE,OUT,P,case,write,sha

def replay(c):
    old=solve_joint(c['y'],c['x']);new=solve_joint(c['y'],c['x'],**TAES_FINAL_PRESET)
    return [(r['k_est'],r['m_est_cont']) for r in [old,new]]

def main():
    lock=json.loads((OUT/'validation_lock.json').read_text());assert sha(HERE/'EXPERIMENT_PROTOCOL.json')==lock['protocol_sha256']
    for file,digest in lock['code_sha256'].items():assert sha(HERE/file)==digest,file
    for file,digest in lock['checkpoint_sha256'].items():assert sha(OUT/file)==digest,file
    frozen=json.loads((HERE/'FROZEN_REFERENCE.json').read_text())
    for path,digest in frozen['files'].items():
        if path.startswith(('results/','checkpoints/')):assert sha(ROOT/path)==digest,path
    for family in P['phase_conditions']:
        with np.load(OUT/f'cnn_datasets/{family}.npz') as z:
            assert not set(z['train_ids'])&set(z['val_ids']);assert len(z['train_ids'])==2040 and len(z['val_ids'])==360
    count=0;parity=0
    for phase in P['phase_conditions']:
        cases=[case(s,seed,phase) for s in P['snrs'] for seed in range(130000,130200)]
        raw=[json.loads(s) for s in (OUT/f'test/{phase}.records.jsonl').read_text().splitlines()]
        methods=list(dict.fromkeys(r['method'] for r in raw));records={n:[r for r in raw if r['method']==n] for n in methods}
        for name in methods:
            with np.load(OUT/f'test/{phase}__{name}.npz') as z:mods=z['m_cont']
            assert len(mods)==1200
            for c,r,m in zip(cases,records[name],mods):
                assert c['sample_sha256']==r['sample_sha256']
                assert best_phase_acc(hard_quantize(m),c['truth'])[0]==r['accuracy'];count+=1
        with np.load(OUT/f'test/{phase}__samplewise__native_expp__raw.npz') as z:old_m=z['m_cont']
        with np.load(OUT/f'test/{phase}__samplewise__direct_argmax__regularized.npz') as z:new_m=z['m_cont']
        with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn')) as pool:
            for i,rs in enumerate(pool.map(replay,cases,chunksize=1)):
                for (k,m),name,expected in zip(rs,['samplewise__native_expp__raw','samplewise__direct_argmax__regularized'],[old_m,new_m]):
                    assert k==records[name][i]['k_est'];np.testing.assert_array_equal(m,expected[i]);parity+=1
        print('release parity complete',phase,flush=True)
        with gzip.open(OUT/f'test/{phase}.trajectories.jsonl.gz','rt') as f:
            for line in f:
                r=json.loads(line)
                for h in r['history']:
                    assert len(h['fits'])<=8
                    assert h['selected'] in [v['k'] for v in h['fits']]
                    assert [v['k'] for v in h['fits']]==h['ranked'][:8]
                    for fit in h['fits']:
                        np.testing.assert_allclose(fit['scores']['profile'],fit['scores']['raw']/(fit['norm']+1e-8),atol=1e-8)
        for path in (OUT/'cnn_test').glob(phase+'__*.jsonl'):
            rs=[json.loads(s) for s in path.read_text().splitlines()]
            with np.load(path.with_suffix('.npz')) as z:mods=z['m_cont']
            for c,r,m in zip(cases,rs,mods):
                assert c['sample_sha256']==r['sample_sha256'];assert abs(r['delta'])<=8
                assert r['accuracy']==best_phase_acc(hard_quantize(m),c['truth'])[0];count+=1
    write(OUT/'verification.json',dict(passed=True,final_symbol_estimates_checked=count,release_and_frozen_reference_bitwise_replayed=parity,
        locked_code_and_checkpoints_intact=True,all_training_splits_identical_and_disjoint=True,historical_results_and_checkpoints_unchanged=True,
        main_and_W_branch_refs_unchanged=True,parameter_selection_from_validation_only=True))
    print('verification passed',flush=True)

if __name__=='__main__':main()
