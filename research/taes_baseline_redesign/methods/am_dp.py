"""Exact fixed-gain DP and finite multi-start alternating minimization."""
from dataclasses import dataclass
import numpy as np
from ..objective import Problem,Q,full_objective,window_objective
from ..interfaces import Ledger,BudgetStop,Status,result,rng_context,observation_id
from ..initialization import window_starts


@dataclass(frozen=True)
class AMConfig:
    alpha: float = 6.
    starts: int = 2
    max_iterations: int = 12
    atol: float = 1e-10
    rtol: float = 1e-10
    seed: int = 0

    def __post_init__(self):
        if any(not isinstance(v,int) or isinstance(v,bool) or v<1 for v in [self.starts,self.max_iterations]) or not np.isfinite([self.atol,self.rtol]).all() or self.atol < 0 or self.rtol < 0:
            raise ValueError('Invalid AM configuration')


def fixed_gain_dp(z, x, g, alpha=6., *, ledger=None):
    p=Problem(z,x,alpha)
    if len(p.y)!=p.M or not np.isfinite(g): raise ValueError('DP needs one aligned window and finite gain')
    if ledger: ledger.charge(dp_calls=1)
    emission=.5*abs(p.y[:,None]-g*p.x[:,None]*Q[None,:])**2
    transition=.5*alpha*abs(Q[:,None]-Q[None,:])**2
    if not np.isfinite(emission).all(): raise FloatingPointError('Nonfinite DP emissions')
    previous=emission[0].copy();back=np.zeros((p.M,4),dtype=np.int8)
    if ledger: ledger.charge(dp_states=4)
    for i in range(1,p.M):
        if ledger: ledger.charge(dp_transitions=16,dp_states=4)
        costs=previous[:,None]+transition
        back[i]=np.argmin(costs,axis=0)
        previous=emission[i]+np.min(costs,axis=0)
    indices=np.empty(p.M,dtype=np.int8);indices[-1]=np.argmin(previous)
    for i in range(p.M-1,0,-1): indices[i-1]=back[i,indices[i]]
    hard=Q[indices]
    if ledger: ledger.charge(dp_cost_checks=1)
    recomputed=window_objective(p.y,p.x,g,hard,alpha)
    if not np.isclose(recomputed,previous.min(),rtol=1e-11,atol=1e-11):
        raise FloatingPointError('DP recurrence/backtracking cost disagreement')
    return hard, float(recomputed)


def solve_window(y,x,k,config=None,rng=None,*,budget=None,ledger=None):
    """Explicit fixed-window entry; only the caller chooses k, never hidden truth."""
    config=config or AMConfig();ledger=ledger or Ledger(budget)
    incumbent=None;sources=[];trace=[];stop='iteration_limit';start_stops=[]
    rng,rng_info=rng_context(config.seed,rng)
    with ledger.phase('initialization'):
        p=Problem(y,x,config.alpha);p.window(k)
    try:
        for start in range(config.starts):
            with ledger.phase('initialization'):
                ledger.check();ledger.charge(initializations=1)
                # Build exactly this start, billing work and RNG consumption once.
                if start==0:
                    m,source=next(window_starts(p,k,1,rng))
                else:
                    m=Q[rng.integers(0,4,size=p.M)];source=f'random_qpsk_start_{start}'
                sources.append(source)
                current=ledger.evaluate(p,k,m)
                if incumbent is None or current.objective < incumbent[2].objective:
                    incumbent=(k,m.copy(),current)
                trace.append(dict(start=start,iteration=0,stage='initial_refit',objective=current.objective))
            seen={m.tobytes()};stop='iteration_limit'
            with ledger.phase('solve'):
                for iteration in range(1,config.max_iterations+1):
                    # Avoid starting a pass when its known discrete work cannot fit.
                    ledger.check(objective_evaluations=3,dp_calls=1,dp_transitions=16*(p.M-1))
                    previous_value=current.objective;previous_m=m.copy()
                    after_gain=ledger.evaluate(p,k,m)
                    g=after_gain.gain
                    trace.append(dict(start=start,iteration=iteration,stage='gain',objective=after_gain.objective))
                    new_m,_=fixed_gain_dp(p.window(k),p.x,g,p.alpha,ledger=ledger)
                    ledger.charge(objective_evaluations=1)
                    after_dp=full_objective(p,k,g,new_m)
                    tolerance=config.atol+config.rtol*max(1.,abs(after_gain.objective))
                    if after_dp > after_gain.objective+tolerance:
                        raise FloatingPointError('AM conditional DP increased objective')
                    trace.append(dict(start=start,iteration=iteration,stage='dp',objective=after_dp))
                    # This is the gain fit belonging to the final new hard sequence.
                    fitted=ledger.evaluate(p,k,new_m)
                    if fitted.objective > after_dp+tolerance:
                        raise FloatingPointError('Exact final gain fit increased objective')
                    trace.append(dict(start=start,iteration=iteration,stage='final_refit',objective=fitted.objective,
                                      pre_refit_gain=g,refit_gain=fitted.gain))
                    m,current=new_m,fitted
                    if current.objective < incumbent[2].objective:
                        incumbent=(k,m.copy(),current)
                    if np.array_equal(m,previous_m):stop='sequence_stable';break
                    if m.tobytes() in seen:stop='repeated_state';break
                    seen.add(m.tobytes())
                    if abs(previous_value-current.objective) <= tolerance:stop='objective_tolerance';break
                start_stops.append(dict(start=start,reason=stop))
        status=Status.COMPLETED;reason='all_starts_finished'
    except BudgetStop as exc:
        status=Status.BUDGET_EXHAUSTED if incumbent is not None else Status.NO_FEASIBLE;reason=str(exc)
    except FloatingPointError as exc:
        status=Status.NUMERICAL_FAILURE;reason=str(exc)
    return result('am_dp_fixed_window',config,ledger,incumbent,status,reason,sources,rng_info,trace,
                  input_id=observation_id(p.y,p.x),
                  diagnostics={'window':int(k),'start_stops':start_stops,
                               'global_optimality':'fixed gain DP only; finite joint AM has no global certificate',
                               'finalization':'returned incumbent was already charged for exact hard gain refit'})
