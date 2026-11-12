"""Supplemental check for every saved delay distribution and resource summary."""
import json
import numpy as np
from ris_blind_sync.solver.core import ls_expp_i,m_sign_init
from .runner import ROOT,OUT,data
from .verify import point_check,paired_interval,accuracies


def main():
    cases=data('test');summary=json.loads((OUT/'delay_test/summary.json').read_text())
    oracle=[json.loads(x) for x in (OUT/'oracle_test/legacy_current_120.jsonl').read_text().splitlines()]
    baseline=json.loads((ROOT/'results/taes_extension_20261112/baselines.json').read_text())['records']
    reference=None;count=0
    for name in summary['pooled']:
        rows=[json.loads(x) for x in (OUT/f'delay_test/{name}.jsonl').read_text().splitlines()]
        with np.load(OUT/f'delay_test/{name}.distributions.npz') as archive:u=archive['u']
        assert u.shape==(1200,2881) and np.min(u)>=0
        np.testing.assert_allclose(u.sum(1),1,atol=1e-12)
        np.testing.assert_array_equal(u.argmax(1),[r['k_est'] for r in rows])
        point_check(rows,summary['pooled'][name]['cnn'])
        for snr in [-4,-2,0,2,4,6]:point_check([r for r in rows if r['snr']==snr],summary['per_snr'][str(snr)][name]['cnn'])
        for i,r in enumerate(rows):
            c=cases[i]; assert (r['snr'],r['seed'],r['sample_sha256'])==(c['snr'],c['seed'],c['sample_sha256'])
            if r['k_est']==c['k_true']:expected=oracle[i]['accuracy_percent']
            elif r['k_est']==baseline[i]['k_coarse']:expected=baseline[i]['methods']['stci_ls']['accuracy_percent']
            else:
                k=r['k_est'];y=c['y'][k:k+320];x=c['x'];m,_=ls_expp_i(y,x,m_sign_init(y,x),6.,2,60)
                expected=float(accuracies(m,c['truth']))
            np.testing.assert_allclose(expected,r['accuracy_percent'],atol=1e-12)
        count+=1200
    ref=[json.loads(x)['accuracy_percent'] for x in (OUT/'delay_test/native_estimated.jsonl').read_text().splitlines()]
    for name in summary['pooled']:
        acc=[json.loads(x)['accuracy_percent'] for x in (OUT/f'delay_test/{name}.jsonl').read_text().splitlines()]
        np.testing.assert_allclose(paired_interval(np.asarray(acc)-ref),summary['pooled'][name]['paired_difference']['modulation_accuracy_percent']['ci95'],atol=1e-10)
    resources=json.loads((OUT/'serial_benchmark/summary.json').read_text())
    for group,methods in resources['summary'].items():
        for name,stats in methods.items():
            values=np.asarray([r['seconds'] for r in resources['rows'] if r['group']==group and r['method']==name])
            assert len(values)==12 and np.min(values)>=0
            np.testing.assert_allclose([values.mean()*1000,*np.percentile(values,[50,95])*1000],[stats[k] for k in ['mean_ms','p50_ms','p95_ms']])
    figures=json.loads((OUT/'figures/manifest.json').read_text())
    from ris_blind_sync.provenance import sha256
    for name,formats in figures.items():
        for suffix,info in formats.items():assert sha256(OUT/f'figures/{name}.{suffix}')==info['sha256']
    r={'passed':True,'delay_distributions_and_phase_readouts_checked':count,
       'serial_benchmark_groups_checked':len(resources['summary']),
       'figure_groups_hash_checked':len(figures),'known_phase_is_oracle_assistance_not_blind_receiver':True}
    with (OUT/'delay_and_resource_verification.json').open('x') as stream:json.dump(r,stream,indent=2)
    print(r)


if __name__=='__main__':main()
