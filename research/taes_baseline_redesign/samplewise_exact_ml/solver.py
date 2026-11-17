"""Finite-event QPSK profile-ML; every legal window is processed, without pruning.

Exactness is a real-arithmetic statement. Float64 comparison/tie tolerances and
reconstruction checks are explicit; this is not an interval-arithmetic certificate.
"""
from dataclasses import dataclass
import math
import time
import numpy as np

Q = np.array([1, 1j, -1, -1j], dtype=np.complex128)
QUARTER = np.pi/2
EPS = np.finfo(float).eps


def vector(c):
    c = np.asarray(c, dtype=np.complex128)
    if c.ndim != 1 or not len(c) or not np.isfinite(c).all():
        raise ValueError('Expected nonempty finite complex vector')
    return c


def normalize(c):
    c = vector(c)
    scale = float(max(np.max(abs(c.real)), np.max(abs(c.imag))))
    z = c.copy() if scale == 0 else c.real/scale+1j*(c.imag/scale)
    if np.any((c != 0) & (z == 0)):
        raise FloatingPointError('Input dynamic range underflows normalization')
    return c, z, scale


def tolerance(value, m):
    return 64*EPS*m*max(1., float(value))


def canonical(q, active):
    """Lexicographically smallest global-QPSK representative; free zeros use 1."""
    q = np.asarray(q, dtype=np.int8).copy()
    if np.any(active): q = (q-q[np.flatnonzero(active)[0]]) % 4
    q[~active] = 0
    return q


def correlation(c, q):
    # QPSK products are exact sign/permutation operations; fsum limits cancellation.
    t = np.conj(Q[q])*c
    return complex(math.fsum(t.real), math.fsum(t.imag))


def support_indices(c, phi):
    # Extended precision is used only to resolve very narrow event intervals.
    t = np.asarray(c, dtype=np.clongdouble)*np.exp(-1j*np.longdouble(phi))
    values = np.array([t.real, t.imag, -t.real, -t.imag])
    return np.argmax(values, axis=0).astype(np.int8)


@dataclass
class WindowSolution:
    indices: np.ndarray
    gain: complex | float
    explained_energy: float
    trace: dict

    @property
    def hard(self): return Q[self.indices]


def result(c, scale, z, q, energy, model, trace):
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError('Reference energy must be finite and positive')
    s = correlation(z, q)
    amplitude = abs(s) if model == 'complex' else max(0., s.real)
    root = amplitude*(scale/math.sqrt(energy))
    improvement = root*root
    if not np.isfinite(improvement):
        raise FloatingPointError('Explained energy cannot be represented in float64')
    gain = s*(scale/energy) if model == 'complex' else max(0., s.real)*(scale/energy)
    return WindowSolution(q.copy(), gain, float(improvement), trace)


def positive_gain(c, energy):
    """Coordinate-wise exact maximization of Re(m^H c); no phase sweep."""
    c, z, scale = normalize(c)
    q = np.argmax(np.array([z.real, z.imag, -z.real, -z.imag]), axis=0).astype(np.int8)
    return result(c, scale, z, q, energy, 'positive',
                  dict(coordinate_states_evaluated=4*len(c), phase_sweep_calls=0))


def phase_sweep(c, energy, *, trace=False):
    """O(M log M) event sweep; numerical ties may require O(M^2) reconstruction.

    All nonempty event intervals and their endpoints/stationary points are
    evaluated. No windows, symbols or intervals are excluded by score bounds.
    """
    c, z, scale = normalize(c); m = len(z); active = z != 0
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError('Reference energy must be finite and positive')
    if scale == 0:
        return result(c, scale, z, np.zeros(m, np.int8), energy, 'complex',
                      dict(nonzero_components=0, event_count=0, intervals=1, phase_sweep_calls=1,
                           normalized_support_max=0., tie_candidates=1))
    events = np.remainder(np.angle(z[active])-np.pi/4, QUARTER)
    ids = np.flatnonzero(active)
    order = np.argsort(events, kind='stable'); events, ids = events[order], ids[order]
    # Events at zero are already crossed by the first open interval's witness.
    positive = (events > 0) & (events < QUARTER)
    positions = events[positive]; update_ids = ids[positive]
    unique, first, counts = np.unique(positions, return_index=True, return_counts=True)
    edges = np.r_[0., unique, QUARTER]
    q0 = support_indices(z, np.longdouble(edges[0])+(np.longdouble(edges[1])-edges[0])/2)
    s0 = correlation(z, q0)
    increments = (1j-1)*np.conj(Q[q0[update_ids]])*z[update_ids]
    prefix = np.cumsum(increments)
    ends = first+counts
    sums = np.r_[s0, s0+prefix[ends-1]] if len(ends) else np.array([s0])
    narrow = np.diff(edges) <= 64*EPS
    rebased = {}
    for i in np.flatnonzero(narrow):
        phi = np.longdouble(edges[i])+(np.longdouble(edges[i+1])-edges[i])/2
        qi = support_indices(z, phi); sums[i] = correlation(z, qi); rebased[int(i)] = qi
    lo, hi = edges[:-1], edges[1:]
    endpoints = np.maximum(sums.real*np.cos(lo)+sums.imag*np.sin(lo),
                           sums.real*np.cos(hi)+sums.imag*np.sin(hi))
    stationary = np.remainder(np.angle(sums), 2*np.pi)
    interior = (lo <= stationary) & (stationary <= hi)
    support = np.where(interior, np.abs(sums), endpoints)
    squared = sums.real**2+sums.imag**2
    tol = tolerance(np.max(squared), m)
    near = np.flatnonzero(squared >= np.max(squared)-tol)
    candidates = []
    for i in near:
        qi = rebased.get(int(i))
        if qi is None:
            qi = q0.copy()
            if i: qi[update_ids[:ends[i-1]]] = (qi[update_ids[:ends[i-1]]]-1) % 4
        qi = canonical(qi, active); si = correlation(z, qi)
        candidates.append((float(si.real**2+si.imag**2), tuple(qi.tolist()), qi, int(i)))
    best = max(v[0] for v in candidates)
    selected = min((v for v in candidates if v[0] >= best-tol), key=lambda v:v[1])
    if abs(math.sqrt(selected[0])-float(np.max(support))) > 4*tolerance(math.sqrt(best), m):
        raise ArithmeticError('Event/support reconstruction mismatch; do not profile')
    info = dict(nonzero_components=int(active.sum()), event_count=int(len(events)),
                zero_boundary_events=int(np.sum(~positive)), unique_interior_events=len(unique),
                intervals=len(sums), narrow_intervals_rebased=int(narrow.sum()), phase_sweep_calls=1,
                normalized_support_max=float(np.max(support)), tie_candidates=len(candidates),
                normalized_score_tolerance=tol, selected_interval=selected[3])
    if trace:
        info.update(interval_edges=edges.tolist(), interval_sums=[[s.real,s.imag] for s in sums],
                    endpoint_or_stationary_support=support.tolist(), stationary_inside=interior.tolist())
    return result(c, scale, z, selected[2], energy, 'complex', info)


def full_window(y, x, model='complex', *, trace=False):
    """Ascending, complete legal-delay scan; no gate, sorting by bounds or budget."""
    y, x = vector(y), vector(x)
    if len(x) > len(y) or model not in ('complex','positive'):
        raise ValueError('Require N>=M and model complex or positive')
    energy = float(np.vdot(x,x).real)
    if not np.isfinite(energy) or energy <= 0: raise ValueError('Invalid reference energy')
    start = time.perf_counter()
    c = np.lib.stride_tricks.sliding_window_view(y,len(x))*np.conj(x)[None,:]
    correlation_seconds = time.perf_counter()-start
    L, M = c.shape; scores = np.empty(L); gains = np.empty(L,complex)
    hard = np.empty((L,M),np.int8); intervals = np.zeros(L,np.int32); sweeps=[]
    window_seconds = np.empty(L); solving = time.perf_counter()
    for k in range(L):
        t = time.perf_counter()
        r = phase_sweep(c[k],energy,trace=trace) if model=='complex' else positive_gain(c[k],energy)
        window_seconds[k] = time.perf_counter()-t
        scores[k], gains[k], hard[k] = r.explained_energy, r.gain, r.indices
        intervals[k] = r.trace.get('intervals',0)
        if trace: sweeps.append(r.trace)
    phase_seconds = time.perf_counter()-solving
    max_score = float(np.max(scores))
    # Relative tolerance is scaled by actual score; never gives tiny signals an absolute unit floor.
    delay_tolerance = 64*EPS*M*max_score
    k = int(np.flatnonzero(scores >= max_score-delay_tolerance)[0])
    residual = y.copy(); residual[k:k+M] -= gains[k]*x*Q[hard[k]]
    norm_y = float(np.vdot(y,y).real); explicit = float(np.vdot(residual,residual).real)
    return dict(k=k,hard=Q[hard[k]],gain=gains[k],explained_energy=float(scores[k]),
                residual_squared=explicit,profile_residual_raw=norm_y-float(scores[k]),record_energy=norm_y,
                scores=scores,gains=gains,all_hard_indices=hard,interval_counts=intervals,
                window_seconds=window_seconds,trajectories=sweeps,
                visited_delays=L,legal_delays=L,coverage=1.,complete_scan=True,
                phase_sweep_calls=L if model=='complex' else 0,closed_form_calls=L if model=='positive' else 0,
                correlation_seconds=correlation_seconds,inner_solve_seconds=phase_seconds,
                total_seconds=time.perf_counter()-start,objective_alpha=0.,gain_model=model,
                delay_tolerance=delay_tolerance)
