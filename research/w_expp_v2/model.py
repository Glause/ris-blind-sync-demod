"""Matrix-free geometry and a common PG kernel for both window penalties."""
from time import perf_counter
import numpy as np
from ris_blind_sync.solver.core import proj_simplex


def box_forward(u, m):
    """B u: full convolution with an M-sample box, O(N) workspace/time."""
    if m < 1:
        raise ValueError('M must be positive')
    c = np.r_[0., np.cumsum(u), np.repeat(np.sum(u), m-1)]
    i = np.arange(len(u)+m-1)
    return c[i+1]-c[np.maximum(0, i-m+1)]


def gram_product(u, m):
    row = box_forward(u, m)
    c = np.r_[0., np.cumsum(row)]
    return c[m:]-c[:-m]


def penalty(u, m, kind='structured'):
    q = float(u@u)
    if kind == 'none':
        return 0., np.zeros_like(u)
    if kind in ('one_d', 'double_one_d'):
        factor = 2. if kind == 'double_one_d' else 1.
        return factor*(1-q), -2*factor*u
    if kind in ('structured', 'half_structured'):
        row = box_forward(u, m)
        factor = .5 if kind == 'half_structured' else 1.
        return factor*(1+row@row/m-2*q), factor*(2*gram_product(u, m)/m-4*u)
    raise ValueError(kind)


def objective_gradient(u, v, m, lam, kind):
    c = v@u
    p, gp = penalty(u, m, kind)
    f = -float(abs(c)**2)
    return f+lam*p, -2*np.real(np.conj(c)*v)+lam*gp, f, p


def hessian_product(d, v, m, lam, kind):
    data = -2*np.real(np.conj(v@d)*v)
    if kind == 'none':
        return data
    if kind in ('one_d', 'double_one_d'):
        return data-2*lam*d*(2 if kind == 'double_one_d' else 1)
    factor = .5 if kind == 'half_structured' else 1.
    return data+factor*lam*(2*gram_product(d, m)/m-4*d)


def initialization(length, centre, mode):
    u = np.zeros(length)
    if mode == 'uniform':
        u[:] = 1/length
    elif mode == 'local_mixture':
        u[max(0, centre-8):min(length, centre+9)] = 1
        u /= u.sum()
        u *= .2
        u[centre] += .8
    elif mode == 'coarse_vertex':
        u[centre] = 1.
    else:
        raise ValueError(mode)
    return u


def locate(correlation, m, centre, config, trace=False):
    started = perf_counter()
    scale = max(float(np.max(abs(correlation)**2)), 1e-30)
    v = correlation/np.sqrt(scale)
    kind = config['kind']
    u = initialization(len(v), centre, config.get('initial_u', 'coarse_vertex'))
    history = []
    if kind == 'direct':
        k = int(np.argmax(abs(correlation)**2))
        u[:] = 0
        u[k] = 1
        steps = 0
    else:
        end = config.get('lambda_end', .1)
        stages = 6
        schedule = config.get('schedule', 'linear')
        penalties = (np.full(stages, end) if schedule == 'fixed' else
                     np.linspace(-1.1*float(np.vdot(v,v).real), end, stages)
                     if schedule == 'negative_start' else np.linspace(0, end, stages))
        steps = int(config.get('steps', 60))
        if steps % stages:
            raise ValueError('Budget must be divisible by stages')
        cpen = 0. if kind == 'none' else 2. if kind == 'one_d' else 4. if kind == 'double_one_d' else (2. if m == 1 else 2*max(2, abs(m-2)))*(.5 if kind == 'half_structured' else 1.)
        if config.get('shared_bound',False):
            cpen=max(cpen,2*max(2,abs(m-2)))
        for stage, lam in enumerate(penalties):
            lipschitz = 2*float(np.vdot(v,v).real)+abs(lam)*cpen
            inverse_step = max(1e-12, 1.01*lipschitz)
            before = objective_gradient(u,v,m,lam,kind)[0] if trace else None
            for _ in range(steps//stages):
                _, gradient, _, _ = objective_gradient(u,v,m,lam,kind)
                next_u = proj_simplex(u-gradient/inverse_step)
                if trace:
                    mapping = float(inverse_step*np.linalg.norm(next_u-u))
                u = next_u
            if trace:
                value, _, f, p = objective_gradient(u,v,m,lam,kind)
                assert value <= before+1e-9*max(1.,abs(before)), 'Fixed-stage descent failed'
                history.append(dict(stage=stage,lambda_value=float(lam),objective_before=before,
                    objective=value,data_objective=f,penalty=p,norm_squared=float(u@u),
                    inverse_step=inverse_step,gradient_mapping_before_last=mapping,
                    k=int(u.argmax()),cumulative_gradients=(stage+1)*(steps//stages)))
        k = int(u.argmax())
    exact = int(np.argmax(abs(correlation)**2))
    p, _ = penalty(u,m,'structured')
    row = dict(k=k,k_exact=exact,gradient_evaluations=steps,correlation_scale=scale,
               final_data_objective=-float(abs(v@u)**2),global_data_gap=1-float(abs(v@u)**2)
               if np.any(correlation) else 0.,norm_squared=float(u@u),structured_penalty=float(p),
               mass_at_true=None,vector_bytes=int(u.nbytes+correlation.nbytes),
               workspace_upper_bound_bytes=int(8*(14*len(u)+6*(len(u)+m-1))),
               runtime_seconds=perf_counter()-started)
    return u,row,history


def stci_matrix_free(y, x):
    """Exact valid-window STCI, expanded into Q short-lag correlations."""
    m = len(x)
    q = max(1, int(np.fix(m/50)))
    if q == 1:
        # Production uses cumulative sums in this degenerate branch, not Q=1
        # moving sums. Preserve its exact statistic for short-pulse tests.
        cumulative = np.zeros(len(y)-m+1,complex)
        statistic = np.zeros(len(cumulative))
        for j in range(m):
            cumulative += y[j:j+len(cumulative)]*np.conj(x[j])
            statistic += abs(cumulative)**2
        return int(statistic.argmax()),statistic
    counts = np.convolve(np.ones(m-q+1), np.ones(q))
    statistic = np.correlate(abs(y)**2,counts*abs(x)**2,'valid')
    for d in range(1,q):
        counts = np.convolve(np.ones(m-q+1),np.ones(q-d))
        sy = y[:-d]*np.conj(y[d:])
        sx = x[:-d]*np.conj(x[d:])
        statistic += 2*np.real(np.correlate(sy,counts*sx,'valid'))
    return int(statistic.argmax()),statistic


def correlations(y, x, modulation):
    return np.correlate(y,x*modulation,'valid')
