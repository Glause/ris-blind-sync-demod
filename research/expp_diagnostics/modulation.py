"""Isolated fixed-gain EXPP-I continuation; production files are never patched."""
from time import perf_counter
import numpy as np
from ris_blind_sync.solver.core import (_difference_gram_product, hard_quantize,
                                      best_phase_acc, m_sign_init)


def project_diamond(m):
    z=np.exp(1j*np.pi/4)*m; bound=np.sqrt(2.)/2
    return np.exp(-1j*np.pi/4)*(np.clip(z.real,-bound,bound)+1j*np.clip(z.imag,-bound,bound))


def gain_ls(y,x,m):
    return np.vdot(m,np.conj(x)*y)/(np.vdot(m,abs(x)**2*m)+1e-8)


def values(y,x,m,g,alpha,penalty,truth=None,true_gain=None):
    f=.5*np.linalg.norm(y-g*x*m)**2+.5*alpha*np.linalg.norm(np.diff(m))**2
    hard=hard_quantize(m)
    d={'unpenalized_objective':float(f),'penalized_objective':float(f-.5*penalty*np.vdot(m,m).real),
       'norm_ratio':float(np.vdot(m,m).real/len(m)),
       'qpsk_distance':float(np.linalg.norm(m-hard)/np.sqrt(len(m))),
       'gain_real':float(np.real(g)),'gain_imag':float(np.imag(g))}
    if truth is not None: d['accuracy_percent']=best_phase_acc(hard,truth)[0]
    if true_gain is not None:
        d['gain_error_four_state_aligned']=float(min(abs(q*g-true_gain) for q in [1,1j,-1,-1j]))
        d['gain_magnitude_error']=float(abs(abs(g)-abs(true_gain)))
    return d


def solve(y,x,config,*,truth=None,true_gain=None,trace=False):
    start=perf_counter(); alpha=config.get('alpha',6.)
    initial=m_sign_init(y,x); m=initial if config.get('initialization','projected')=='legacy' else project_diamond(initial)
    abs_reference_squared=np.abs(x)**2
    reference_conjugate_observation=np.conj(x)*y
    g=gain_ls(y,x,m); history=[]; evaluations=0; final_penalty=0.
    for outer in range(config.get('gain_passes',2)):
        old_gain=g
        gain_squared=float(np.abs(g)**2)
        curvature=float(gain_squared*float(np.max(abs_reference_squared))+4*alpha+1e-8)
        # Unit-modulus reference: exact eigenvalue of the Neumann first-difference Gram.
        threshold=float(abs(g)**2+alpha*(2+2*np.cos(np.pi/len(x)))) if len(x)>1 else float(abs(g)**2)
        family=config['family']; stages=config['stages']
        if family=='zero': penalties=np.linspace(0,2.5*curvature-1,stages)
        elif family=='negative' or family=='legacy': penalties=np.linspace(-1,5,stages)*curvature/2-1
        elif family=='none': penalties=np.zeros(stages)
        elif family=='below': penalties=np.full(stages,.9*threshold)
        elif family=='above': penalties=np.full(stages,1.1*threshold)
        else: raise ValueError(family)
        for stage,penalty in enumerate(penalties):
            step=1/(curvature+abs(penalty)+1e-8)
            relative=0.; mapping=0.; iterations=0
            for iteration in range(config['inner_steps']):
                previous=m.copy()
                gradient=(gain_squared*abs_reference_squared*m-np.conj(g)*reference_conjugate_observation
                           +alpha*_difference_gram_product(m)-penalty*m)
                m=project_diamond(m-step*gradient); evaluations+=1; iterations+=1
                relative=float(np.linalg.norm(m-previous)/max(np.linalg.norm(previous),1e-12))
                mapping=float(np.linalg.norm(previous-m)/step/np.sqrt(len(m)))
                if config.get('tolerance') and relative<config['tolerance']: break
            final_penalty=float(penalty)
            if trace:
                history.append({'kind':'penalty','pass':outer+1,'stage':stage+1,'lambda_repo':float(penalty),
                   'lambda_source':float(penalty/2),'hessian_max':threshold,'curvature_bound':curvature,
                   'lambda_threshold_ratio':float(penalty/max(threshold,1e-12)),
                   'gradient_evaluations':iterations,'cumulative_gradient_evaluations':evaluations,
                   'relative_change':relative,'projected_gradient_mapping_pre_last_step':mapping,
                   'gain_change_since_pass_start':float(abs(g-old_gain)),
                   **values(y,x,m,g,alpha,penalty,truth,true_gain)})
        g=gain_ls(y,x,m)
        if trace:
            history.append({'kind':'gain_update','pass':outer+1,'gain_change':float(abs(g-old_gain)),
                'gradient_evaluations':0,'cumulative_gradient_evaluations':evaluations,
                **values(y,x,m,g,alpha,final_penalty,truth,true_gain)})
    result={'m_cont':m,'m_hard':hard_quantize(m),'gain':g,'gradient_evaluations':evaluations,
            'final_lambda_repo':final_penalty,
            'runtime_seconds':perf_counter()-start,'trace':history,
            **values(y,x,m,g,alpha,final_penalty,truth,true_gain)}
    return result


def configurations():
    settings={'legacy_current_120':{'family':'legacy','stages':60,'inner_steps':1,'initialization':'legacy','comparison':'published reference; 120 gradients'}}
    settings['legacy_current_120_feasible']={'family':'legacy','stages':60,'inner_steps':1,'initialization':'projected','comparison':'initial-feasibility control; 120 gradients'}
    for family in ['zero','negative','none','below','above']:
        for inner in [1,5,10,25]:
            settings[f'{family}_budget100_inner{inner}']={'family':family,'stages':50//inner,'inner_steps':inner,'comparison':'100 optimization gradients, two gain passes'}
        for inner in [1,10,25]:
            settings[f'{family}_stages10_inner{inner}']={'family':family,'stages':10,'inner_steps':inner,'comparison':'10 stages per gain pass; unequal total gradients'}
        settings[f'{family}_stages10_tol']={'family':family,'stages':10,'inner_steps':25,'tolerance':1e-4,'comparison':'10 stages per pass; at most 500 gradients'}
    return settings
