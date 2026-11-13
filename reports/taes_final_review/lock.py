"""Certify validation decisions and commit all model hashes before test access."""
import json,subprocess
import numpy as np
from .run import OUT,HERE,P,sha,write,case
from ris_blind_sync.evaluation.metrics import paired_bootstrap_difference

def main():
    assert not (OUT/'test').exists()
    choice=json.loads((OUT/'validation_selection.json').read_text());chosen=choice['selected']
    rows=[json.loads(s) for s in (OUT/'validation/positive_real.records.jsonl').read_text().splitlines()]
    a=[r for r in rows if r['method']=='samplewise__direct_argmax__raw'];b=[r for r in rows if r['method']==chosen]
    seeds=sorted({r['seed'] for r in a});delta=[np.mean([y['accuracy']-x['accuracy'] for x,y in zip(a,b) if x['seed']==s]) for s in seeds]
    interval=paired_bootstrap_difference(np.zeros(len(delta)),delta)
    assert chosen.endswith('__raw') or interval['ci95'][0]>0,'No clear validation improvement: review before further execution'
    checkpoints={str(p.relative_to(OUT)):sha(p) for p in sorted((OUT/'cnn_training').glob('*/checkpoint.pth'))};assert len(checkpoints)==6
    # Save original validation arrays now, verify identities against already completed records.
    for phase in P['phase_conditions']:
        rows=[json.loads(s) for s in (OUT/f'validation/{phase}.records.jsonl').read_text().splitlines() if json.loads(s)['method']==chosen]
        lo,hi=P['validation_seeds'];cases=[case(s,seed,phase) for s in P['snrs'] for seed in range(lo,hi+1)]
        assert [r['sample_sha256'] for r in rows]==[c['sample_sha256'] for c in cases]
        with (OUT/f'validation/{phase}.inputs.npz').open('xb') as f:np.savez_compressed(f,y=np.stack([c['y'] for c in cases]),x=np.stack([c['x'] for c in cases]),truth=np.stack([c['truth'] for c in cases]))
    datasets={}
    for phase in P['phase_conditions']:
        path=OUT/f'cnn_datasets/{phase}.npz'
        with np.load(path) as z:
            datasets[phase]=dict(sha256=sha(path),train_ids=z['train_ids'].tolist(),validation_ids=z['val_ids'].tolist())
    assert datasets['positive_real']['train_ids']==datasets['uniform_phase']['train_ids']
    code={p.name:sha(p) for p in HERE.glob('*.py')}
    record=dict(protocol_sha256=sha(HERE/'EXPERIMENT_PROTOCOL.json'),selected_mathematical=chosen,
        validation_accuracy_improvement=interval,cnn_selection=json.loads((OUT/'cnn_validation_selection.json').read_text()),
        checkpoint_sha256=checkpoints,datasets=datasets,code_sha256=code,
        validation_summary_sha256=sha(OUT/'validation/summary.json'),cnn_validation_sha256=sha(OUT/'cnn_validation/summary.json'),
        test_seeds=P['test_seeds'],note='Commit lock before run test or evaluate_cnn test; all confirmatory choices use validation only.')
    write(OUT/'validation_lock.json',record);print('locked',chosen,interval,flush=True)

if __name__=='__main__':main()
