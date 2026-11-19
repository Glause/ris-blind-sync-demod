"""Integer GA on delay and samplewise QPSK genes. No exact-search fallback."""
from dataclasses import dataclass
import numpy as np
from ..objective import Problem,Q,hard_sequence
from ..initialization import coarse_energy_delay,observed_sequence
from ..interfaces import Ledger,BudgetStop,Status,result,rng_context,observation_id


@dataclass(frozen=True)
class GAConfig:
    alpha: float = 6.
    population: int = 16
    generations: int = 12
    elite: int = 2
    tournament: int = 3
    delay_mutation: float = .3
    phase_mutation: float | None = None
    stall_generations: int = 6
    seed: int = 0
    trace: bool = True
    initialization: str = 'energy'

    def __post_init__(self):
        if self.initialization not in ('energy','stci'):raise ValueError('Unknown observation-only initialization')
        for v in [self.population,self.generations,self.elite,self.tournament,self.stall_generations]:
            if not isinstance(v,int) or isinstance(v,bool) or v<1:raise ValueError('GA counts must be positive integers')
        if self.population<2 or self.elite>=self.population:raise ValueError('Need at least two individuals and fewer elites')
        for p in [self.delay_mutation,self.phase_mutation]:
            if p is not None and (not np.isfinite(p) or not 0<=p<=1):raise ValueError('Mutation probabilities must be in [0,1]')


def decode(chromosome, problem):
    a=np.asarray(chromosome)
    if a.shape!=(problem.M+1,) or not np.issubdtype(a.dtype,np.integer):
        raise ValueError('Integer chromosome must have one delay and M phase genes')
    problem.window(int(a[0]))
    if not ((a[1:]>=0)&(a[1:]<4)).all():raise ValueError('Infeasible phase gene')
    return int(a[0]),Q[a[1:]]


def encode(k,m,problem):
    problem.window(k);m=hard_sequence(m,problem.M)
    return np.r_[k,np.argmin(abs(m[:,None]-Q[None,:]),axis=1)].astype(np.int64)


def random_individual(problem,rng):
    return np.r_[rng.integers(problem.L),rng.integers(0,4,size=problem.M)].astype(np.int64)


def variation(a,b,problem,config,rng):
    child=np.where(rng.random(problem.M+1)<.5,a,b).copy()
    if rng.random()<config.delay_mutation:
        # Whole-domain mutation, not a hidden STCI gate.
        child[0]=rng.integers(0,problem.L)
    probability=1/problem.M if config.phase_mutation is None else config.phase_mutation
    mask=rng.random(problem.M)<probability
    child[1:][mask]=(child[1:][mask]+rng.integers(1,4,size=int(mask.sum())))%4
    return child


def fitness(problem,chromosome,ledger):
    k,m=decode(chromosome,problem)
    return ledger.evaluate(problem,k,m)


def solve(y,x,config=None,rng=None,*,budget=None,ledger=None):
    config=config or GAConfig();ledger=ledger or Ledger(budget)
    rng,rng_info=rng_context(config.seed,rng)
    incumbent=None;trace=[];history=[];sources=[];duplicates_allowed=0
    with ledger.phase('initialization'):
        p=Problem(y,x,config.alpha)
    size=min(config.population,p.L*4**p.M)
    effective_elite=min(config.elite,size-1)

    def consider(gene,evaluation,stage,generation):
        nonlocal incumbent
        k,m=decode(gene,p)
        if incumbent is None or evaluation.objective<incumbent[2].objective:
            incumbent=(k,m.copy(),evaluation)
        history.append(incumbent[2].objective)
        if config.trace:trace.append(dict(stage=stage,generation=generation,chromosome=gene.tolist(),
                                         objective=evaluation.objective,best_objective=incumbent[2].objective))

    try:
        population=[];scores=[];seen=set()
        with ledger.phase('initialization'):
            ledger.check(objective_evaluations=1)
            if config.initialization=='stci':
                from ris_blind_sync.solver.core import build_sliding_matrix,stci_coarse
                k=stci_coarse(build_sliding_matrix(p.y,p.M),p.x)
            else:k=coarse_energy_delay(p)
            warm=encode(k,observed_sequence(p,k),p)
            for i in range(size):
                ledger.check(objective_evaluations=1);ledger.charge(initializations=1)
                if i==0:gene=warm;source='observation_energy_peak_and_fourth_power_slicer'
                else:
                    source='random_full_delay_samplewise_qpsk'
                    for attempt in range(40):
                        ledger.check();gene=random_individual(p,rng)
                        if gene.tobytes() not in seen:break
                        ledger.charge(duplicate_rejections=1)
                    else:duplicates_allowed+=1
                sources.append(source);seen.add(gene.tobytes())
                value=fitness(p,gene,ledger);population.append(gene);scores.append(value)
                consider(gene,value,'initial_population',0)
        stall=0;reason='generation_limit'
        with ledger.phase('solve'):
            for generation in range(1,config.generations+1):
                ledger.check();old_best=incumbent[2].objective
                order=np.argsort([e.objective for e in scores],kind='stable')
                next_population=[population[i].copy() for i in order[:effective_elite]]
                next_scores=[scores[i] for i in order[:effective_elite]]
                ledger.charge(fitness_cache_hits=effective_elite)
                seen={g.tobytes() for g in next_population}
                while len(next_population)<size:
                    ledger.check(objective_evaluations=1)
                    for attempt in range(40):
                        ledger.charge(offspring_proposals=1)
                        parents=[]
                        for _ in range(2):
                            candidates=rng.integers(0,size,size=config.tournament)
                            winner=min(candidates,key=lambda i:scores[i].objective)
                            parents.append(population[winner])
                        gene=variation(*parents,p,config,rng)
                        if gene.tobytes() not in seen:break
                        ledger.charge(duplicate_rejections=1)
                    else:duplicates_allowed+=1
                    seen.add(gene.tobytes());value=fitness(p,gene,ledger)
                    next_population.append(gene);next_scores.append(value)
                    consider(gene,value,'offspring',generation)
                population,scores=next_population,next_scores
                ledger.charge(generations_completed=1)
                stall=stall+1 if incumbent[2].objective>=old_best else 0
                if stall>=config.stall_generations:reason='stall_generations';break
        status=Status.COMPLETED
    except BudgetStop as exc:
        status=Status.BUDGET_EXHAUSTED if incumbent is not None else Status.NO_FEASIBLE;reason=str(exc)
    except FloatingPointError as exc:
        status=Status.NUMERICAL_FAILURE;reason=str(exc)
    return result('joint_integer_ga',config,ledger,incumbent,status,reason,sources,rng_info,trace,
                  input_id=observation_id(p.y,p.x),
                  diagnostics=dict(effective_population=size,effective_elite=effective_elite,
                                   best_objective_history=history,duplicate_attempt_limit=40,
                                   duplicates_allowed_after_attempt_limit=duplicates_allowed,
                                   global_optimality='none',
                                   finalization='incumbent gain/objective cached from a billed exact evaluation'))
