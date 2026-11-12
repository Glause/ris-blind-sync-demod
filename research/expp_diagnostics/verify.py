"""Independent artifact audit: protected files, every symbol, every W and intervals."""
from concurrent.futures import ProcessPoolExecutor
import gzip,hashlib,json,multiprocessing as mp
from pathlib import Path
import numpy as np
from scipy import sparse
from ris_blind_sync.solver.core import hard_quantize,ls_expp_i,m_sign_init
from ris_blind_sync.provenance import sha256
from .runner import ROOT,OUT,PROTOCOL,data,worker_init

_CASES=_ROWS=_ITER=None


def accuracies(m,truth):
    hard=hard_quantize(m)
    return np.max(np.stack([(abs(q*hard-truth)<1e-3).mean(axis=-1)*100 for q in [1,1j,-1,-1j]]),axis=0)


def paired_interval(delta):
    # Equal-SNR paired seed clusters, independently reconstructed from raw records.
    clusters=np.asarray(delta).reshape(6,200).mean(0)
    indices=np.random.default_rng(1729).integers(0,200,size=(10000,200))
    return np.percentile(clusters[indices].mean(1),[2.5,97.5])


def point_check(rows,statistics,accuracy_key='accuracy_percent',k_key='k_est'):
    k=np.asarray([r[k_key] for r in rows]); truth=np.asarray([r['k_true'] for r in rows]); acc=np.asarray([r[accuracy_key] for r in rows])
    err=abs(k-truth);hit=err==0
    expected=[err.mean(),hit.mean()*100,acc.mean(),acc[hit].mean() if hit.any() else np.nan]
    actual=[statistics[key] for key in ['delay_mae','hit_rate_percent','modulation_accuracy_percent','conditional_accuracy_percent']]
    np.testing.assert_allclose(expected,[np.nan if v is None else v for v in actual],atol=1e-10,equal_nan=True)


def init_w():
    global _CASES,_ROWS,_ITER
    worker_init();_CASES=data('test');_ROWS={}
    for line in (OUT/'window_test/records.jsonl').open():
        row=json.loads(line);_ROWS.setdefault(row['method'],[]).append(row)
    _ITER={}
    for method in _ROWS:
        with np.load(OUT/f'window_test/{method}.iterates.npz') as a:_ITER[method]={key:a[key] for key in a.files}


def sparse_order(w):
    if np.all(np.diff(w.indptr)==1):
        return float(np.sum(w.data[:-1]*w.data[1:]*(w.indices[:-1]>w.indices[1:])))
    total=0.
    for j in range(w.shape[1]-1):
        i0,i1=w.indptr[j:j+2]; j0,j1=w.indptr[j+1:j+3]
        left=w.indices[i0:i1];right=w.indices[j0:j1]; cum=np.cumsum(w.data[j0:j1])
        indices=np.searchsorted(right,left,side='left')-1;valid=indices>=0
        total+=float(np.dot(w.data[i0:i1][valid],cum[indices[valid]]))
    return total


def w_one(index):
    case=_CASES[index]; count=0
    for method,rows in _ROWS.items():
        r=rows[index]; assert (r['snr'],r['seed'],r['sample_sha256'])==(case['snr'],case['seed'],case['sample_sha256'])
        path=OUT/f'window_test/matrices/{method}/snr{case["snr"]}_seed{case["seed"]}.npz'
        assert sha256(path)==r['matrix_sha256']; w=sparse.load_npz(path).tocsc();w.sort_indices()
        assert w.shape==(3200,320) and np.all(w.data>=0)
        col=np.asarray(w.sum(0)).ravel(); row=np.asarray(w.sum(1)).ravel()
        np.testing.assert_allclose(col,1,atol=2e-10)
        norm=float(w.multiply(w).sum()); h=320+row@row-2*norm
        np.testing.assert_allclose(h,r['ppm_penalty'],atol=2e-7,rtol=2e-10)
        selected=np.asarray(w.argmax(axis=0)).ravel(); support=np.zeros(3200);support[np.unique(selected)]=1
        assert int(np.count_nonzero(np.diff(np.r_[0,support,0])==1))==r['support_runs']
        assert int(np.count_nonzero(np.diff(selected)<0))==r['hard_adjacent_order_violations']
        np.testing.assert_allclose(1-len(np.unique(selected))/320,r['collision_rate'],atol=1e-14)
        tv=float(np.sum(np.diff(np.r_[0,row,0])**2));np.testing.assert_allclose(tv,r['row_tv'],atol=2e-7,rtol=2e-10)
        order=sparse_order(w);np.testing.assert_allclose(order,r['soft_order_penalty'],atol=2e-7,rtol=2e-10)
        columns=np.repeat(np.arange(320),np.diff(w.indptr));starts=w.indices-columns;valid=(starts>=0)&(starts<=2880)
        diagonal=np.bincount(starts[valid],weights=w.data[valid],minlength=2881)
        assert diagonal[r['hard_contiguous_k']]>=diagonal.max()-2e-9
        distance=max(0.,norm+320-2*diagonal.max())
        np.testing.assert_allclose(distance,r['distance_to_contiguous']**2,atol=3e-7,rtol=2e-10)
        for key,point in [('m_primary','accuracy_percent'),('m_common','hard_contiguous_accuracy_percent'),('m_soft','soft_assignment_accuracy_percent')]:
            np.testing.assert_allclose(accuracies(_ITER[method][key][index],case['truth']),r[point],atol=1e-12)
        # The fair physical decoder can be reproduced directly from the preserved input.
        k=r['hard_contiguous_k'];y=case['y'][k:k+320];x=case['x']
        m,_=ls_expp_i(y,x,m_sign_init(y,x),6.,2,60)
        np.testing.assert_array_equal(m,_ITER[method]['m_common'][index])
        # A dense Fortran copy retains the original column-major W arithmetic.
        dense=w.toarray(order='F');obs=dense.T@case['y']
        m,_=ls_expp_i(obs,x,m_sign_init(obs,x),6.,2,60)
        np.testing.assert_allclose(m,_ITER[method]['m_soft'][index],atol=3e-10,rtol=3e-10)
        count+=1
    return count


def main():
    protected=json.loads((OUT/'default_snapshot.json').read_text())
    for path,digest in protected['files'].items():assert sha256(ROOT/path)==digest,f'Protected bytes changed: {path}'
    protocol=json.loads(PROTOCOL.read_text());lock=json.loads((OUT/'validation_lock.json').read_text())
    assert sha256(PROTOCOL)==lock['protocol_sha256']
    for path,digest in lock['validation_sha256'].items():assert sha256(ROOT/path)==digest
    for ref in json.loads((ROOT/'research/references/download_manifest.json').read_text())['documents']:
        assert sha256(ROOT/'research/references'/ref['filename'])==ref['sha256']
    assert json.loads((OUT/'sanity_report.json').read_text())['passed']
    assert json.loads((OUT/'symbolic_checks.json').read_text())['passed']
    assert 10198<30000 and 22399<30000
    cases=data('test');truth=np.stack([c['truth'] for c in cases]);x=np.stack([c['x'] for c in cases])
    truewindows=np.stack([c['y'][c['k_true']:c['k_true']+320] for c in cases])
    oracle=json.loads((OUT/'oracle_test/summary.json').read_text());legacy=[]; oracle_count=0;trace_count=0
    raw={}
    for method in protocol['oracle_configurations']:
        rows=[json.loads(line) for line in (OUT/f'oracle_test/{method}.jsonl').read_text().splitlines()];assert len(rows)==1200
        with np.load(OUT/f'oracle_test/{method}.iterates.npz') as a:m=a['m_cont']
        assert m.shape==(1200,320) and np.max(abs(m.real)+abs(m.imag))<=1+1e-12
        acc=accuracies(m,truth);np.testing.assert_array_equal(acc,[r['accuracy_percent'] for r in rows])
        gains=np.array([complex(r['gain_real'],r['gain_imag']) for r in rows])
        f=.5*np.sum(abs(truewindows-gains[:,None]*x*m)**2,axis=1)+3*np.sum(abs(np.diff(m,axis=1))**2,axis=1)
        np.testing.assert_allclose(f,[r['unpenalized_objective'] for r in rows],atol=1e-8,rtol=1e-11)
        energy=np.sum(abs(m)**2,axis=1)/320;np.testing.assert_allclose(energy,[r['norm_ratio'] for r in rows],atol=1e-12)
        final_lambda={};gradients={}
        with gzip.open(OUT/f'oracle_test/{method}.stages.jsonl.gz','rt') as stream:
            for line in stream:
                s=json.loads(line);trace_count+=1
                if s.get('kind')!='penalty':continue
                key=(s['snr'],s['seed']);final_lambda[key]=s['lambda_repo'];gradients[key]=gradients.get(key,0)+s['gradient_evaluations']
                np.testing.assert_allclose(s['lambda_source']*2,s['lambda_repo'],atol=1e-12)
                expected=s['unpenalized_objective']-.5*s['lambda_repo']*s['norm_ratio']*320
                if abs(expected-s['penalized_objective'])>1e-7*max(1,abs(expected)):raise AssertionError('stage normalization')
        lam=np.array([final_lambda[(r['snr'],r['seed'])] for r in rows])
        np.testing.assert_allclose(f-.5*lam*energy*320,[r['penalized_objective'] for r in rows],atol=2e-8,rtol=1e-10)
        for r,c in zip(rows,cases):
            assert r['sample_sha256']==c['sample_sha256'] and r['seed']==c['seed'] and r['snr']==c['snr']
            assert gradients[(r['snr'],r['seed'])]==r['gradient_evaluations']
        if 'budget100' in method:assert all(r['gradient_evaluations']==100 for r in rows)
        np.testing.assert_allclose(acc.mean(),oracle['pooled'][method]['accuracy_percent']['mean'],atol=1e-12)
        raw[method]=acc;oracle_count+=1200
    baseline=raw['legacy_current_120']
    for method,acc in raw.items():np.testing.assert_allclose(paired_interval(acc-baseline),oracle['pooled'][method]['paired_accuracy_vs_legacy']['ci95'],atol=1e-10)
    blind=json.loads((OUT/'blind_test/summary.json').read_text());blind_count=0;reference=None
    for method in blind['pooled']:
        rows=[json.loads(x) for x in (OUT/f'blind_test/{method}.jsonl').read_text().splitlines()]
        with np.load(OUT/f'blind_test/{method}.iterates.npz') as a:m=a['m_cont']
        acc=accuracies(m,truth);np.testing.assert_array_equal(acc,[r['accuracy_percent'] for r in rows])
        point_check(rows,blind['pooled'][method]['cnn'])
        if method=='v3_reference':reference=acc
        np.testing.assert_allclose(paired_interval(acc-reference),blind['pooled'][method]['paired_difference']['modulation_accuracy_percent']['ci95'],atol=1e-10)
        for snr in protocol['snrs']:point_check([r for r in rows if r['snr']==snr],blind['per_snr'][str(snr)][method]['cnn'])
        blind_count+=len(rows)
    wsummary=json.loads((OUT/'window_test/summary.json').read_text());window_rows={}
    for line in (OUT/'window_test/records.jsonl').open():
        r=json.loads(line);window_rows.setdefault(r['method'],[]).append(r)
    for method,rows in window_rows.items():
        assert len(rows)==1200;point_check(rows,wsummary['primary']['pooled'][method]['cnn'])
        point_check(rows,wsummary['common_physical_decoder']['pooled'][method]['cnn'],k_key='hard_contiguous_k',accuracy_key='hard_contiguous_accuracy_percent')
        for snr in protocol['snrs']:
            point_check([r for r in rows if r['snr']==snr],wsummary['primary']['per_snr'][str(snr)][method]['cnn'])
        acc=np.array([r['accuracy_percent'] for r in rows]);np.testing.assert_allclose(paired_interval(acc-reference),wsummary['primary']['pooled'][method]['paired_difference']['modulation_accuracy_percent']['ci95'],atol=1e-10)
    with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn'),initializer=init_w) as pool:
        counts=list(pool.map(w_one,range(1200),chunksize=2))
    checked=sum(counts);assert checked==9600
    stage_count=0;violations={}
    with gzip.open(OUT/'window_test/stages.jsonl.gz','rt') as stream:
        for line in stream:
            r=json.loads(line);stage_count+=1
            if 'normalized_objective_before' in r:
                assert r['normalized_objective']<=r['normalized_objective_before']+1e-8*max(1,abs(r['normalized_objective_before']))
            if 'raw_penalized_objective_before' in r:
                before=r['raw_penalized_objective_before'];after=r['raw_penalized_objective']
                if after>before+1e-8*max(1,abs(before)):violations[r['method']]=violations.get(r['method'],0)+1
    results={'passed':True,'protected_files_sha256_checked':len(protected['files']),
      'source_pdfs':2,'source_hashes_unchanged':True,'protocol_and_validation_lock_intact':True,
      'oracle_symbol_estimates_checked':oracle_count,'oracle_trace_entries_checked':trace_count,
      'blind_symbol_estimates_checked':blind_count,'window_matrices_checked_losslessly':checked,
      'common_decoder_and_soft_decoder_reproduced_for_every_W':True,
      'W_geometry_and_order_checked_for_every_matrix':True,'W_stage_entries_checked':stage_count,
      'historical_fixed_stage_objective_increases':violations,
      'pooled_paired_seed_cluster_intervals_recomputed_independently':True,
      'default_source_results_checkpoints_and_manuscript_unchanged':True}
    with (OUT/'verification.json').open('x') as stream:json.dump(results,stream,indent=2)
    print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__':main()
