"""Audit every retained prediction, controlled split, trace and timing statistic."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from ris_blind_sync.solver.core import best_phase_acc
from ris_blind_sync.solver.candidate_search import solve_joint
from ris_blind_sync.learning.cnn import CNN1D
from ris_blind_sync.evaluation.metrics import paired_bootstrap_difference
from ris_blind_sync.provenance import sha256

DATA=ROOT/'results/taes_extension_20261112'
PAPER=ROOT/'manuscript/IEEE_TAES_regular_template_latex'
REPORT=Path(__file__).resolve().parent
Q=np.asarray([1,1j,-1,-1j])


def main():
    torch.set_num_threads(1)
    protocol_path=ROOT/'docs/TAES_EXTENSION_PROTOCOL.json'
    protocol=json.loads(protocol_path.read_text())
    assert protocol_path.read_bytes()==subprocess.check_output(['git','show','67a574c:docs/TAES_EXTENSION_PROTOCOL.json'],cwd=ROOT)
    old=json.loads((ROOT/'results/reproduction_20261112/evaluation.json').read_text())
    with np.load(ROOT/protocol['source_test_archive']) as archive:
        original={key:archive[key] for key in archive.files}
    reports={}; all_symbols={}; count=0
    for task in ('baselines','ablation','cnn_centres'):
        d=json.loads((DATA/f'{task}.json').read_text()); reports[task]=d
        assert d['protocol_sha256']==sha256(protocol_path)
        assert d['source_signal_sha256']==sha256(ROOT/protocol['source_test_archive'])
        assert len(d['records'])==1200 and d['snrs']==[-4,-2,0,2,4,6]
        assert sha256(DATA/f'{task}.symbols.npz')==d['symbols_sha256']
        with np.load(DATA/f'{task}.symbols.npz') as archive:
            symbols={key:archive[key] for key in archive.files}
        all_symbols[task]=symbols
        for method,states in symbols.items():
            assert states.shape==(1200,320) and np.all(states<=3)
            accuracies=[]; errors=[]
            for i,row in enumerate(d['records']):
                assert row['sample_sha256']==old['records'][i]['sample_sha256']
                assert (row['snr'],row['seed'],row['k_true'])==tuple(old['records'][i][key] for key in ('snr','seed','k_true'))
                estimate=row['methods'][method]
                assert 0<=estimate['k_est']<=2880
                accuracy,_=best_phase_acc(Q[states[i]],original['truth'][i])
                assert accuracy==estimate['accuracy_percent']
                accuracies.append(accuracy); errors.append(abs(estimate['k_est']-row['k_true'])); count+=1
            accuracies,errors=np.asarray(accuracies),np.asarray(errors)
            def check_summary(summary,mask):
                hit=errors[mask]==0; acc=accuracies[mask]
                point=[errors[mask].mean(),100*hit.mean(),acc.mean(),acc[hit].mean() if hit.any() else np.nan]
                actual=[summary['cnn'][key] for key in ('delay_mae','hit_rate_percent','modulation_accuracy_percent','conditional_accuracy_percent')]
                np.testing.assert_allclose(point,[np.nan if v is None else v for v in actual],equal_nan=True)
                assert summary['cnn']['n_exact_delay']==int(hit.sum())
            check_summary(d['pooled'][method],np.ones(1200,dtype=bool))
            for snr in protocol['snrs']:
                mask=np.asarray([r['snr']==snr for r in d['records']]); assert mask.sum()==200
                check_summary(d['per_snr'][str(snr)][method],mask)
            # Independent seed-cluster computation of the pooled accuracy interval.
            matrix=(accuracies-np.asarray([r['acc_math'] for r in old['records']])).reshape(6,200)
            independent=paired_bootstrap_difference(np.zeros(200),matrix.mean(axis=0))
            np.testing.assert_allclose(independent['ci95'],d['pooled'][method]['paired_difference']['modulation_accuracy_percent']['ci95'])
    np.testing.assert_array_equal(all_symbols['ablation']['no_delay_extreme'],all_symbols['ablation']['v3'])
    assert all(r['methods']['no_delay_extreme']['k_est']==r['methods']['v3']['k_est'] for r in reports['ablation']['records'])
    np.testing.assert_array_equal(Q[all_symbols['baselines']['v3']],original['m_math'])
    np.testing.assert_array_equal(Q[all_symbols['baselines']['v3_cnn']],original['m_cnn'])
    np.testing.assert_array_equal(all_symbols['cnn_centres']['mixture_to_mathematical'],all_symbols['baselines']['v3_cnn'])
    assert all(row['methods']['oracle']['k_est']==row['k_true'] for row in reports['baselines']['records'])
    with np.load(ROOT/'checkpoints/cnn_record_split_seed0_training/dataset.npz') as archive:
        features,labels=archive['features'],archive['labels']
        train_ids,val_ids=archive['train_record_ids'],archive['validation_record_ids']
    states=[]
    for mode in ('raw','mathematical','mixture'):
        folder=ROOT/f'checkpoints/centre_ablation_{mode}'
        summary=json.loads((folder/'summary.json').read_text())
        np.testing.assert_array_equal(train_ids,summary['training_record_ids'])
        np.testing.assert_array_equal(val_ids,summary['validation_record_ids'])
        assert set(train_ids).isdisjoint(val_ids)
        assert summary['best_epoch']==max(summary['history'],key=lambda h:h['validation_accuracy'])['epoch']
        assert sha256(folder/'best.pth')==summary['checkpoint_sha256']
        state=torch.load(folder/'best.pth',map_location='cpu',weights_only=True); states.append(state)
        model=CNN1D(); model.load_state_dict(state); model.eval()
        with torch.inference_mode():
            pred=np.concatenate([model(torch.from_numpy(batch)).argmax(1).numpy() for batch in np.array_split(features[val_ids].reshape(-1,2,321),3)])
        truth=labels[val_ids].reshape(-1)
        assert float(np.mean(pred==truth))==summary['best_validation_accuracy']
    original_state=torch.load(ROOT/protocol['checkpoint'],map_location='cpu',weights_only=True)
    assert all(torch.equal(value,original_state[key]) for key,value in states[-1].items())
    cases=json.loads((DATA/'cases.json').read_text())
    assert cases['protocol_sha256']==sha256(protocol_path)
    for item,frozen in zip(cases['cases'],protocol['examples']):
        assert all(item[key]==frozen[key] for key in frozen)
        i=next(i for i,r in enumerate(old['records']) if r['snr']==item['snr'] and r['seed']==item['seed'])
        trace=solve_joint(original['y'][i],original['x'][i],trace=True)['trace']
        assert trace==item['trace']
    timing=json.loads((DATA/'timing.json').read_text()); assert len(timing['records'])==1200
    assert len(timing['cpu_affinity'])==1 and timing['torch_threads']==1
    for key,summary in timing['pooled'].items():
        values=np.asarray([r[key] for r in timing['records']]); assert np.min(values)>=0
        np.testing.assert_allclose([values.mean()*1000,*np.percentile(values,[50,95])*1000],[summary[k] for k in ('mean_ms','p50_ms','p95_ms')])
    gpu=timing['gpu_supplement']; assert gpu['n']==1200 and gpu['warmup']==30
    np.testing.assert_allclose([np.mean(gpu['times_seconds'])*1000,*np.percentile(gpu['times_seconds'],[50,95])*1000],[gpu[k] for k in ('mean_ms','p50_ms','p95_ms')])
    figure_manifest=json.loads((PAPER/'figures/extension_manifest.json').read_text())
    for name,digest in figure_manifest['inputs'].items(): assert sha256(DATA/f'{name}.json')==digest
    for name,formats in figure_manifest['figures'].items():
        for suffix,digest in formats.items(): assert sha256(PAPER/f'figures/{name}.{suffix}')==digest
    for name in ('IEEEtaes.cls','IEEEtaes.bst'):
        assert (PAPER/name).read_bytes()==subprocess.check_output(['git','show',f'6783c58:manuscript/IEEE_TAES_regular_template_latex/{name}'],cwd=ROOT)
    for diagram in ('overall_framework','qpsk_convex_hull'):
        for extension in ('pdf','eps'):
            assert (PAPER/f'figures/{diagram}_standalone.{extension}').stat().st_size>1000
    log=(PAPER/'pc_drlu_draft.log').read_text()
    assert not re.search(r'Overfull|undefined|Some font shapes|^!',log,re.M)
    console=(REPORT/'final_compile.log').read_text(); assert 'already defined' not in console
    text=subprocess.check_output(['pdftotext','-layout',str(PAPER/'pc_drlu_draft.pdf'),'-'],text=True)
    assert '\ufffd' not in text
    assert not re.search(r'\.py\b|\.pth\b|\.json\b|src/|\?\?',text)
    for required in ('Algorithm 1','Algorithm 2','Proof:','Proposition','87.17','74.01','91.44','136.567'):
        assert required.lower() in text.lower(),required
    info=subprocess.check_output(['pdfinfo',str(PAPER/'pc_drlu_draft.pdf')],text=True)
    pages=int(re.search(r'Pages:\s+(\d+)',info).group(1)); assert 11<=pages<=13
    aux=(PAPER/'pc_drlu_draft.aux').read_text()
    for label in ('alg:math_solver','alg:cnn_correction','prop:vertices','fig:overall_framework','fig:qpsk_hull','fig:baselines','fig:cases','tab:runtime'):
        assert f'\\newlabel{{{label}}}' in aux,label
    fonts=subprocess.check_output(['pdffonts',str(PAPER/'pc_drlu_draft.pdf')],text=True)
    assert 'Type 3' not in fonts
    subprocess.run([sys.executable,str(PAPER/'update_results.py'),'--check'],check=True,cwd=ROOT)
    result={'passed':True,'test_records':1200,'independent_seed_clusters':200,
        'methods_by_task':{k:len(v['method_order']) for k,v in reports.items()},
        'symbol_estimates_recomputed':count,'all_per_snr_and_pooled_point_metrics_verified':True,
        'all_pooled_paired_accuracy_intervals_independently_verified':True,
        'default_v3_and_cnn_exact_reproduction':True,'no_delay_penalty_predictions_identical':True,
        'training_splits_common_and_disjoint':True,'mixture_checkpoint_tensors_exactly_reproduced':True,
        'fixed_cases_replayed':3,'cpu_timing_samples':1200,'gpu_timing_samples':1200,
        'paper_pages':pages,'algorithms':2,'propositions':1,'unresolved_references':0,'overfull_boxes':0,
        'ieee_class_and_bst_unchanged':True,'pdf_sha256':sha256(PAPER/'pc_drlu_draft.pdf'),
        'remaining_warnings':['Supplied IEEEtaes.cls internally names IEEEphot.','Upstream algorithm.sty has a non-UTF-8 comment; ignored in rendered content.']}
    (REPORT/'validation_report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
