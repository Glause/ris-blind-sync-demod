"""Post-test objective audit, not a new selected/deployed receiver."""
import json
from time import perf_counter
import numpy as np
from ris_blind_sync.solver.core import build_sliding_matrix,m_sign_init
from ris_blind_sync.provenance import sha256,environment
from .runner import ROOT,OUT,PROTOCOL,data


def main():
    folder=OUT/'delay_test'; summary=json.loads((folder/'summary.json').read_text()); names=list(summary['pooled'])
    distributions={name:np.load(folder/f'{name}.distributions.npz')['u'] for name in names}
    coarse=json.loads((ROOT/'results/taes_extension_20261112/baselines.json').read_text())['records']
    cases=data('test'); stats={name:[] for name in names}; start=perf_counter()
    with (OUT/'delay_closed_form_audit.jsonl').open('x') as stream:
        for index,case in enumerate(cases):
            y,x=case['y'],case['x']; k=coarse[index]['k_coarse']; assert case['sample_sha256']==coarse[index]['sample_sha256']
            Y=build_sliding_matrix(y,len(x))
            for mode,m in [('known',case['truth']),('estimated',m_sign_init(y[k:k+len(x)],x))]:
                v=Y.conj().T@(x*m); v[abs(np.arange(len(v))-k)>len(x)//2]=0
                c=float(np.linalg.norm(v)**2); exact_k=int(np.argmax(abs(v)**2)); best=float(np.max(abs(v)**2))
                for name in [name for name in names if name.endswith('_'+mode)]:
                    u=distributions[name][index]; gamma=0. if name.startswith('none_') else 2*c
                    optimum=best+gamma; attained=float(abs(np.vdot(v,u))**2+gamma*(u@u))
                    gap=optimum-attained; vertex_gap=best-float(abs(v[int(u.argmax())])**2)
                    assert gap>=-1e-10*max(1,abs(optimum))
                    row={'snr':case['snr'],'seed':case['seed'],'method':name,'exact_vertex_k':exact_k,
                         'returned_k':int(u.argmax()),'global_objective':optimum,'attained_objective':attained,
                         'objective_gap':gap,'relative_gap':float(gap/max(abs(optimum),1e-20)),
                         'vertex_score_gap':vertex_gap,'same_index_as_exact':int(u.argmax())==exact_k}
                    stats[name].append(row);stream.write(json.dumps(row)+'\n')
    result={'provenance':environment(),'protocol_sha256':sha256(PROTOCOL),
       'scope':'Analytical/postprocessing audit only. For gamma>=0, max over simplex is max_k |v_k|^2+gamma, attained by a best vertex. No defaults, selection or receiver outputs change.',
       'methods':{name:{'n':len(rows),'fraction_same_index':float(np.mean([r['same_index_as_exact'] for r in rows])),
          'relative_objective_gap_mean':float(np.mean([r['relative_gap'] for r in rows])),
          'relative_objective_gap_max':float(np.max([r['relative_gap'] for r in rows]))} for name,rows in stats.items()},
       'elapsed_seconds':perf_counter()-start}
    with (OUT/'delay_closed_form_summary.json').open('x') as stream: json.dump(result,stream,indent=2)


if __name__=='__main__':main()
