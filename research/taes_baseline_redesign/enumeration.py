"""Tiny exact joint reference, never imported by an optimization baseline."""
from itertools import product
import numpy as np
from .objective import Problem, Q, evaluate_hard


def enumerate_joint(y, x, alpha=6., *, symmetry_reduced=False, max_length=7):
    problem=Problem(y,x,alpha)
    if problem.M > max_length or max_length > 7: raise ValueError('Reference enumeration is limited to M <= 7')
    best=None; count=0; visited=[]
    for k in range(problem.L):
        visited.append(k)
        length=problem.M-1 if symmetry_reduced else problem.M
        for indices in product(range(4),repeat=length):
            m=Q[np.array((0,)+indices if symmetry_reduced else indices,dtype=int)]
            evaluation=evaluate_hard(problem,k,m);count+=1
            if best is None or evaluation.objective < best['objective']:
                best=dict(k=k,hard=m.copy(),gain=evaluation.gain,objective=evaluation.objective)
    return best | dict(evaluations=count,visited_delays=visited,complete_scan=True,
                       scope='tiny exact joint profiled enumeration only',symmetry_reduced=symmetry_reduced)
