"""Validation-only delay selection and a committed pre-test lock."""
import gzip,json
from time import perf_counter
from ris_blind_sync.solver.core import build_sliding_matrix,stci_coarse,m_sign_init
from ris_blind_sync.provenance import environment,sha256
from .runner import data,OUT,PROTOCOL
from . import delay


def main():
    assert (OUT/'oracle_validation/selection.json').exists()
    p=json.loads(PROTOCOL.read_text()); cases=[c for c in data('validation') if c['seed']<p['validation_seed_start']+p['delay_validation_samples_per_snr']]
    folder=OUT/'delay_validation'; folder.mkdir(exist_ok=False); rows=[]; start=perf_counter()
    methods=['native','positive','convex_negative','none','fixed','convex_negative_restricted']
    with (folder/'records.jsonl').open('x') as stream,gzip.open(folder/'stages.jsonl.gz','xt',compresslevel=3) as stages:
        for case in cases:
            y,x=case['y'],case['x']; k=stci_coarse(build_sliding_matrix(y,len(x)),x)
            estimated=m_sign_init(y[k:k+len(x)],x)
            for supplied,label in [(case['truth'],'known_modulation'),(estimated,'estimated_modulation')]:
                for method in methods:
                    restricted=method.endswith('_restricted'); family='convex_negative' if restricted else method
                    result=delay.solve(y,x,supplied,k,family,restricted=restricted,trace=True)
                    row={key:case[key] for key in ('snr','seed','k_true','sample_sha256')}
                    row.update(modulation=label,method=method,k_est=result['k'],
                        gradient_evaluations=result['gradient_evaluations'],runtime_seconds=result['runtime_seconds'],
                        norm_ratio=float(result['u']@result['u']))
                    rows.append(row); stream.write(json.dumps(row)+'\n')
                    stages.write(''.join(json.dumps({'snr':case['snr'],'seed':case['seed'],'method':method,'modulation':label,**s})+'\n' for s in result['trace']))
    stats={}
    for method in methods:
        sub=[r for r in rows if r['method']==method and r['modulation']=='estimated_modulation']
        stats[method]={'hit':sum(r['k_est']==r['k_true'] for r in sub)/len(sub),
                       'mae':sum(abs(r['k_est']-r['k_true']) for r in sub)/len(sub)}
    eligible=['positive','convex_negative','none','fixed']
    selected=min(eligible,key=lambda name:(-stats[name]['hit'],stats[name]['mae'],name))
    result={'provenance':environment(),'protocol_sha256':sha256(PROTOCOL),'selected':selected,
            'stats_estimated_only':stats,'elapsed_seconds':perf_counter()-start}
    with (folder/'summary.json').open('x') as stream: json.dump(result,stream,indent=2)
    print('delay validation selected',selected,stats,flush=True)


if __name__=='__main__': main()
