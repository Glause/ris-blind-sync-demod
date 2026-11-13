"""Matched receivers differing only in window penalty and explicit search factors."""
from time import perf_counter
import resource
import numpy as np
from ris_blind_sync.solver.core import m_sign_init,ls_expp_i,score_window,hard_quantize,best_phase_acc
from .model import stci_matrix_free,correlations,locate
from .common import P


def demod(y,x,k):
    z=y[k:k+len(x)]
    return ls_expp_i(z,x,m_sign_init(z,x),P['phase']['alpha'],P['phase']['gain_passes'],P['phase']['steps_per_pass'])


def candidates(v,centre,kmax,half):
    if kmax==1:return np.array([centre])
    indices=np.arange(max(0,centre-half),min(len(v),centre+half+1))
    return indices[np.lexsort((indices,-abs(v[indices])**2))[:kmax]]


def solve(y,x,config,trace=False):
    started=perf_counter();coarse,_=stci_matrix_free(y,x);pre_time=perf_counter()-started
    k=coarse;mod=m_sign_init(y[k:k+len(x)],x);history=[];counts=0;phase_count=0
    times=dict(stci=pre_time,correlation=0.,window_optimization=0.,candidate_screening=0.,demodulation=0.)
    kmax=config.get('K',8);half=config.get('H',8)
    for outer in range(P['outer_am']):
        tick=perf_counter();v=correlations(y,x,mod);times['correlation']+=perf_counter()-tick
        tick=perf_counter();u,located,stages=locate(v,len(x),k,config,trace)
        times['window_optimization']+=perf_counter()-tick;counts+=located['gradient_evaluations']
        tick=perf_counter();selected=candidates(v,located['k'],kmax,half);times['candidate_screening']+=perf_counter()-tick
        scores=[];best=None
        for j in selected:
            tick=perf_counter();next_mod,gain=demod(y,x,int(j));times['demodulation']+=perf_counter()-tick
            score=score_window(y[j:j+len(x)],x,next_mod)
            phase_count+=P['phase']['gain_passes']*P['phase']['steps_per_pass']
            scores.append(dict(k=int(j),score=score,gain_real=float(gain.real),gain_imag=float(gain.imag)))
            if best is None or score>best[0] or (score==best[0] and j<best[1]):
                best=(score,int(j),next_mod,gain)
        score,k,mod,gain=best
        if trace:history.append(dict(outer=outer,window=located,stages=stages,candidates=scores,k_selected=k))
    elapsed=perf_counter()-started
    return dict(k_est=k,m_cont=mod,u=u,k_coarse=coarse,score=score,
                gain_real=float(gain.real),gain_imag=float(gain.imag),runtime_seconds=elapsed,
                stage_times_seconds=times,window_gradient_evaluations=counts,phase_gradient_evaluations=phase_count,
                phase_candidates=phase_count//120,process_peak_rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                explicit_workspace_bound_bytes=located['workspace_upper_bound_bytes']+int(y.nbytes+x.nbytes+mod.nbytes),
                last_window=located,history=history)


def accuracy(mod,truth):return best_phase_acc(hard_quantize(mod),truth)[0]


def main_configs(lambdas=None):
    configs={}
    if lambdas is None:
        for kind in ['one_d','structured']:
            for lam in P['lambda_end_grid']:
                for k in P['primary_search_K']:
                    configs[f'{kind}_l{lam}_K{k}']=dict(kind=kind,lambda_end=lam,K=k)
    else:
        for kind in ['one_d','structured']:
            for k in P['primary_search_K']:
                configs[f'{kind}_selected_K{k}']=dict(kind=kind,lambda_end=lambdas[kind],K=k)
    for k in P['primary_search_K']:configs[f'direct_K{k}']=dict(kind='direct',K=k)
    return configs


def all_configs(lambdas):
    configs=main_configs(lambdas)
    # Prespecified full strength grid: diagnostic, never a new test selection.
    for kind in ['one_d','structured']:
        for lam in P['lambda_end_grid']:
            if lam!=lambdas[kind]:configs[f'{kind}_grid_l{lam}']=dict(kind=kind,lambda_end=lam,K=8)
    configs['no_penalty_K8']=dict(kind='none',lambda_end=0.,K=8)
    configs['double_one_d_l0.1']=dict(kind='double_one_d',lambda_end=.1,K=8)
    configs['half_structured_l0.1']=dict(kind='half_structured',lambda_end=.1,K=8)
    for kind in ['one_d','structured']:
        configs[f'{kind}_shared_bound']=dict(kind=kind,lambda_end=lambdas[kind],K=8,shared_bound=True)
    for kind in ['one_d','double_one_d','structured','half_structured']:
        configs[f'{kind}_shape_l0.1_shared']=dict(kind=kind,lambda_end=.1,K=8,shared_bound=True)
    for kind in ['one_d','structured']:
        base=dict(kind=kind,lambda_end=lambdas[kind],K=8)
        for mode in ['fixed','negative_start']:configs[f'{kind}_{mode}']=base|dict(schedule=mode)
        for init in ['uniform','local_mixture']:configs[f'{kind}_{init}']=base|dict(initial_u=init)
        for steps in [30,120]:configs[f'{kind}_steps{steps}']=base|dict(steps=steps)
        configs[f'{kind}_K4']=base|dict(K=4)
        for half in [0,16]:configs[f'{kind}_H{half}']=base|dict(H=half)
    configs['direct_K4']=dict(kind='direct',K=4)
    configs['direct_H0']=dict(kind='direct',K=8,H=0)
    configs['direct_H16']=dict(kind='direct',K=8,H=16)
    return configs
