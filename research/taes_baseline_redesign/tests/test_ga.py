import ast
from pathlib import Path
import numpy as np
import pytest
from research.taes_baseline_redesign.methods import ga
from research.taes_baseline_redesign.objective import Problem,Q,full_objective,exact_gain
from research.taes_baseline_redesign.interfaces import Ledger,Budget,Status


def arrays():
    rng=np.random.default_rng(304)
    return rng.normal(size=10)+1j*rng.normal(size=10),(.2+rng.random(5))*np.exp(1j*rng.normal(size=5))


@pytest.mark.parametrize('seed',range(5))
def test_replay_feasibility_and_elitism(seed):
    y,x=arrays();config=ga.GAConfig(population=10,generations=5,seed=seed)
    a=ga.solve(y,x,config);b=ga.solve(y,x,config)
    assert a.k==b.k and a.common_objective==b.common_objective
    np.testing.assert_array_equal(a.hard,b.hard)
    assert a.trace==b.trace and a.work==b.work and a.rng==b.rng
    assert a.status==Status.COMPLETED and a.work['initializations']==10
    p=Problem(y,x,config.alpha)
    for row in a.trace:
        gene=np.array(row['chromosome']);k,m=ga.decode(gene,p)
        np.testing.assert_array_equal(ga.encode(k,m,p),gene)
        assert np.isclose(row['objective'],full_objective(p,k,exact_gain(p,k,m),m))
    assert np.max(np.diff(a.diagnostics['best_objective_history']))<=0
    assert a.output_gain==a.refit_gain


@pytest.mark.parametrize('limit',[0,1,10,13])
def test_ga_budget_retains_feasible_incumbent(limit):
    y,x=arrays();r=ga.solve(y,x,ga.GAConfig(population=10),budget=Budget(max_evaluations=limit))
    assert r.work['objective_evaluations']<=limit
    assert r.status==(Status.NO_FEASIBLE if limit==0 else Status.BUDGET_EXHAUSTED)
    if limit:assert np.isin(r.hard,Q).all() and r.common_objective is not None


def test_zero_time_budget_and_external_rng():
    y,x=arrays();a=ga.solve(y,x,budget=Budget(max_seconds=0.));assert a.status==Status.NO_FEASIBLE
    a=ga.solve(y,x,rng=np.random.default_rng(4));b=ga.solve(y,x,rng=np.random.default_rng(4))
    assert a.trace==b.trace and a.rng['optimizer_seed'] is None


def test_whole_domain_mutation_and_no_block_constraint():
    p=Problem(np.ones(20),np.ones(3));cfg=ga.GAConfig(delay_mutation=1,phase_mutation=1)
    rng=np.random.default_rng(6);a=np.zeros(4,dtype=int);delays=set()
    for _ in range(400):
        child=ga.variation(a,a,p,cfg,rng);k,m=ga.decode(child,p);delays.add(k)
        assert (child[1:]!=0).all()
    assert delays==set(range(p.L))


def test_degenerate_space_duplicates_and_invalid_genes():
    r=ga.solve([0],[1],ga.GAConfig(population=10,generations=3))
    assert r.common_objective==0 and r.diagnostics['effective_population']==4
    p=Problem([1,2],[1])
    for gene in [np.array([0.,1.]),np.array([2,0]),np.array([0,4])]:
        with pytest.raises(ValueError):ga.decode(gene,p)


def test_no_proposed_or_enumeration_fallback(monkeypatch):
    from research.taes_baseline_redesign import enumeration
    monkeypatch.setattr(enumeration,'enumerate_joint',lambda *a,**k:pytest.fail('GA called exhaustive reference'))
    tree=ast.parse(Path(ga.__file__).read_text())
    imports=[n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
    assert not any('enumeration' in (n or '') or 'candidate_search' in (n or '') for n in imports)
    y,x=arrays();r=ga.solve(y,x,budget=Budget(max_evaluations=1))
    assert r.work['objective_evaluations']==1
