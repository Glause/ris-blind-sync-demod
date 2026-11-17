"""Small A1 scans and a read-only native EXPP-I adapter."""
from dataclasses import dataclass,field
import numpy as np
from ..objective import Problem,Evaluation
from ..interfaces import Ledger,BudgetStop,Status,result,rng_context,observation_id
from .am_dp import AMConfig,solve_window


@dataclass(frozen=True)
class EXPPConfig:
    alpha: float=6.
    outer: int=2
    inner: int=60


def expp_window(y,x,k,config=None,*,ledger=None,budget=None):
    from ris_blind_sync.solver.core import ls_expp_i,m_sign_init,hard_quantize
    config=config or EXPPConfig();ledger=ledger or Ledger(budget)
    if config.outer<1 or config.inner<1:raise ValueError('Positive native iteration counts required')
    incumbent=None;continuous=None;native_gain=None
    with ledger.phase('initialization'):
        p=Problem(y,x,config.alpha);z=p.window(k)
    try:
        with ledger.phase('initialization'):
            ledger.charge(initializations=1)
            initial=m_sign_init(z,p.x);hard=hard_quantize(initial)
            incumbent=(k,hard,ledger.evaluate(p,k,hard))
        with ledger.phase('solve'):
            ledger.check(objective_evaluations=1)
            continuous,native_gain=ls_expp_i(z,p.x,initial,config.alpha,config.outer,config.inner)
            # Native routine is atomic; no claim of mid-kernel deadline enforcement.
            ledger.work.gradients+=config.outer*config.inner
            hard=hard_quantize(continuous)
            evaluated=ledger.evaluate(p,k,hard)
            incumbent=(k,hard,evaluated)
        status=Status.COMPLETED;reason='native_kernel_finished'
    except BudgetStop as exc:
        status=Status.BUDGET_EXHAUSTED if incumbent else Status.NO_FEASIBLE;reason=str(exc)
        continuous=None
    except (FloatingPointError,ValueError) as exc:
        status=Status.NUMERICAL_FAILURE;reason=str(exc);continuous=None
    return result('readonly_expp_fixed_window',config,ledger,incumbent,status,reason,
                  ['native_m_sign_init'],input_id=observation_id(p.y,p.x),continuous=continuous,
                  diagnostics={'native_gain':native_gain,'gain_stabilizer':1e-8,
                  'common_gain_stabilizer':0.,'native_kernel_atomic':True,
                  'native_output_not_selected_by_common_score':True})


@dataclass(frozen=True)
class ScanConfig:
    inner: AMConfig | EXPPConfig | None=None
    method: str='am_dp'
    seed: int=0
    order: tuple | None=None

    def __post_init__(self):
        if self.method not in ('am_dp','expp'):raise ValueError('Scan method must be am_dp or expp')
        expected=AMConfig if self.method=='am_dp' else EXPPConfig
        if self.inner is None:object.__setattr__(self,'inner',expected())
        if not isinstance(self.inner,expected):raise TypeError(f'{self.method} requires {expected.__name__}')


def solve(y,x,config=None,rng=None,*,budget=None):
    config=config or ScanConfig();ledger=Ledger(budget)
    rng,rng_info=rng_context(config.seed,rng);incumbent=None;records=[]
    with ledger.phase('initialization'):
        p=Problem(y,x,config.inner.alpha)
        if p.M>32 or p.L>64:raise ValueError('A1 wrapper is restricted to small algebraic scans')
        order=list(range(p.L)) if config.order is None else list(config.order)
        if sorted(order)!=list(range(p.L)):raise ValueError('Order must cover every legal delay exactly once')
        if config.method not in ['am_dp','expp']:raise ValueError('Unknown inner method')
    status=Status.COMPLETED;reason='all_delays_finished'
    try:
        with ledger.phase('solve'):
            for k in order:
                ledger.charge(delays_started=1)
                r=(solve_window(p.y,p.x,k,config.inner,rng,ledger=ledger) if config.method=='am_dp'
                   else expp_window(p.y,p.x,k,config.inner,ledger=ledger))
                records.append({'delay':k,'status':r.status.value,'config_id':r.config_id,
                                'hard':r.hard,'refit_gain':r.refit_gain,'objective':r.common_objective,
                                'initializations':r.initialization_sources,'stop_reason':r.stop_reason})
                if r.hard is not None:
                    candidate=(k,r.hard,Evaluation(r.refit_gain,r.common_objective))
                    if incumbent is None or r.common_objective<incumbent[2].objective:incumbent=candidate
                if r.status!=Status.COMPLETED:
                    status=r.status;reason=r.stop_reason;break
                ledger.work.delays_completed+=1
    except BudgetStop as exc:
        status=Status.BUDGET_EXHAUSTED if incumbent else Status.NO_FEASIBLE;reason=str(exc)
    return result('small_full_delay_'+config.method,config,ledger,incumbent,status,reason,
                  [s for row in records for s in row['initializations']],rng_info,
                  input_id=observation_id(p.y,p.x),
                  diagnostics={'windows':records,'visited_delays':[r['delay'] for r in records],
                               'coverage':len(records)/p.L,
                               'complete_scan':len(records)==p.L and status==Status.COMPLETED,
                               'joint_global_optimality':False})
