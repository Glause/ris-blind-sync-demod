import numpy as np
from research.taes_baseline_redesign.campaign_analysis import bootstrap_summary,holm
from research.taes_baseline_redesign.campaign_worker import metric


def test_cluster_not_optimizer_replication_and_conditional_denominator():
    records={};ref={}
    for seed in range(5):
        for snr in range(6):
            key=(snr,seed);ref[key]={'hit':1,'accuracy':80}
            records[key]=[dict(hit=1,accuracy=70.,delay_error=0,objective=3.,seconds=.01,status='completed'),dict(hit=0,accuracy=30.,delay_error=2,objective=4.,seconds=.02,status='budget')]
    r,_,_=bootstrap_summary(records,ref,B=100,seed=1)
    assert r['record_seed_clusters']==5 and r['signal_observations']==30 and r['optimizer_or_network_runs']==60
    assert r['Hit_percent']['estimate']==50 and r['Modulation_Accuracy']['estimate']==50
    assert r['Own_hit_accuracy']['estimate']==70 and r['common_hit_denominator_runs']==30


def test_holm_and_no_feasible_output_policy():
    np.testing.assert_allclose(holm([.01,.04,.2]),[.03,.08,.2])
    r,m=metric({},None,None);assert not r['feasible_output'] and m is None and r['accuracy']==0 and r['delay_error'] is None
