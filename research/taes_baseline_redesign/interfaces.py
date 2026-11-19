"""Result identities, cooperative hard work limits, and exclusive phase timing."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
import hashlib
import json
from time import perf_counter
import numpy as np
from .objective import evaluate_hard


class Status(str, Enum):
    COMPLETED = 'completed'
    BUDGET_EXHAUSTED = 'budget_exhausted_with_feasible_output'
    NO_FEASIBLE = 'no_feasible_output'
    NUMERICAL_FAILURE = 'numerical_failure'
    UNVERIFIED = 'not_implemented_or_unverified'


@dataclass(frozen=True)
class Budget:
    max_seconds: float | None = None
    max_evaluations: int | None = None
    max_dp_calls: int | None = None
    max_dp_transitions: int | None = None
    max_delays: int | None = None

    def __post_init__(self):
        for name, v in asdict(self).items():
            if v is not None and (not np.isfinite(v) or v < 0 or isinstance(v, (bool,np.bool_)) or
                                  (name != 'max_seconds' and not isinstance(v,(int,np.integer)))):
                raise ValueError('Budget limits must be finite nonnegative counts/time')


@dataclass
class Work:
    objective_evaluations: int = 0
    dp_calls: int = 0
    dp_transitions: int = 0
    dp_states: int = 0
    dp_cost_checks: int = 0
    gradients: int = 0
    line_searches: int = 0
    delays_started: int = 0
    delays_completed: int = 0
    initializations: int = 0
    generations_completed: int = 0
    offspring_proposals: int = 0
    duplicate_rejections: int = 0
    fitness_cache_hits: int = 0


class BudgetStop(RuntimeError): pass


class Ledger:
    """All starts are billed. Time limits are cooperative, never hard real time."""
    _limits = {'objective_evaluations':'max_evaluations', 'dp_calls':'max_dp_calls',
               'dp_transitions':'max_dp_transitions', 'delays_started':'max_delays'}

    def __init__(self, budget=None, clock=perf_counter):
        self.budget = budget or Budget(); self.work = Work(); self.clock = clock
        self.started = clock(); self.times = {'initialization':0., 'solve':0.}
        self._phase = None; self._phase_started = self.started

    def check(self, **additional):
        if self.budget.max_seconds is not None and self.clock()-self.started >= self.budget.max_seconds:
            raise BudgetStop('time_limit')
        for key, amount in additional.items():
            if amount < 0: raise ValueError('Cannot refund work')
            limit = getattr(self.budget, self._limits[key], None) if key in self._limits else None
            if limit is not None and getattr(self.work, key)+amount > limit:
                raise BudgetStop(self._limits[key])

    def charge(self, **amounts):
        self.check(**amounts)
        for key, value in amounts.items(): setattr(self.work, key, getattr(self.work, key)+value)

    def evaluate(self, problem, k, m):
        self.charge(objective_evaluations=1)
        return evaluate_hard(problem, k, m)

    @contextmanager
    def phase(self, name):
        now = self.clock(); previous = self._phase
        if previous: self.times[previous] += now-self._phase_started
        self._phase = name; self._phase_started = now
        try: yield
        finally:
            now = self.clock(); self.times[name] += now-self._phase_started
            self._phase = previous; self._phase_started = now

    def timing(self):
        total = self.clock()-self.started
        return dict(initialization_seconds=self.times['initialization'], solve_seconds=self.times['solve'],
                    total_seconds=total, overhead_seconds=max(0., total-sum(self.times.values())),
                    time_limit_semantics='cooperative; current NumPy/native kernel may finish after deadline')


def jsonable(v):
    if is_dataclass(v): return jsonable(asdict(v))
    if isinstance(v, Enum): return v.value
    if isinstance(v, np.ndarray): return jsonable(v.tolist())
    if isinstance(v, dict): return {str(k):jsonable(x) for k,x in v.items()}
    if isinstance(v, (list, tuple)): return [jsonable(x) for x in v]
    if isinstance(v, (complex, np.complexfloating)): return {'real':float(v.real),'imag':float(v.imag)}
    if isinstance(v, np.generic): return v.item()
    return v


def identity(config):
    return hashlib.sha256(json.dumps(jsonable(config),sort_keys=True,allow_nan=False).encode()).hexdigest()[:16]


def observation_id(y,x):
    h=hashlib.sha256()
    for a in (y,x):
        a=np.ascontiguousarray(a,dtype=np.complex128)
        h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def rng_context(seed, rng=None):
    external = rng is not None
    rng = np.random.default_rng(seed) if rng is None else rng
    if not isinstance(rng, np.random.Generator): raise TypeError('Pass an explicit numpy Generator')
    state = jsonable(rng.bit_generator.state)
    return rng, dict(optimizer_seed=None if external else seed, origin='external_rng' if external else 'config_seed', initial_state=state)


@dataclass
class SolverResult:
    method: str
    config_id: str
    status: Status
    stop_reason: str
    input_id: str | None = None
    k: int | None = None
    hard: np.ndarray | None = None
    output_gain: complex | None = None
    refit_gain: complex | None = None
    common_objective: float | None = None
    initialization_sources: list = field(default_factory=list)
    rng: dict = field(default_factory=dict)
    timing: dict = field(default_factory=dict)
    work: dict = field(default_factory=dict)
    trace: list = field(default_factory=list)
    continuous: np.ndarray | None = None
    diagnostics: dict = field(default_factory=dict)

    def to_dict(self): return jsonable(self)


def result(method, config, ledger, incumbent, status, reason, sources=(), rng_info=None, trace=None, **extra):
    r = SolverResult(method,identity(config),status,reason, initialization_sources=list(sources),
                     rng=rng_info or {}, timing=ledger.timing(),work=asdict(ledger.work),trace=trace or [])
    if incumbent is not None:
        k, m, evaluation = incumbent
        r.k=int(k); r.hard=m.copy(); r.output_gain=evaluation.gain
        r.refit_gain=evaluation.gain; r.common_objective=evaluation.objective
    for k,v in extra.items(): setattr(r,k,v)
    return r
