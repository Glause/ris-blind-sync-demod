"""Statistical gates for cluster-preserving and conditional estimands."""
import numpy as np
from .statistics import summarize


def test_identical_methods_have_exactly_zero_paired_intervals():
    rows=[dict(snr=s,seed=j,k_true=10,k_est=10+(j%2),accuracy_percent=40+5*j,sample_sha256=f'{s}_{j}') for s in [-4,-2,0,2,4,6] for j in range(5)]
    r=summarize({'a':rows,'b':rows},{'a':'a','b':'a'},replicates=200)
    for metric,result in r['pooled']['b']['paired'].items():
        assert result['delta']==0 and result['ci95']==[0.,0.]
    assert r['pooled']['a']['n_seed_clusters']==5
    assert r['pooled']['a']['metrics']['conditional_accuracy_percent']['mean']==50


def test_seed_cluster_replicating_snr_does_not_increase_independent_n():
    rows=[dict(snr=s,seed=j,k_true=0,k_est=j,accuracy_percent=20+10*j,sample_sha256=f'{s}_{j}') for s in [-4,-2,0,2,4,6] for j in range(5)]
    r=summarize({'a':rows},{'a':'a'},replicates=200)
    for metric in ['delay_mae','hit_rate_percent','modulation_accuracy_percent']:
        np.testing.assert_allclose(r['pooled']['a']['metrics'][metric]['ci95'],r['per_snr']['0']['a']['metrics'][metric]['ci95'])


def test_common_hit_and_own_hit_are_distinct_estimands():
    a=[];b=[]
    for s in [-4,-2,0,2,4,6]:
        for j in range(5):
            common=dict(snr=s,seed=j,k_true=0,sample_sha256=f'{s}_{j}')
            a.append(common|dict(k_est=0 if j<3 else 1,accuracy_percent=90 if j<2 else 10))
            b.append(common|dict(k_est=0 if j<2 else 1,accuracy_percent=80))
    r=summarize({'a':a,'b':b},{'a':'a','b':'a'},replicates=200)
    assert r['pooled']['b']['paired_common_hit_accuracy']['delta']==-10
    assert r['pooled']['b']['paired']['conditional_accuracy_percent']['delta']>0
