"""The common full-record discrete objective. No stabilizer in exact gain fits."""
from dataclasses import dataclass
import numpy as np

Q = np.array([1, 1j, -1, -1j], dtype=np.complex128)
Q.setflags(write=False)


@dataclass(frozen=True)
class Problem:
    y: np.ndarray
    x: np.ndarray
    alpha: float = 6.

    def __post_init__(self):
        y, x = (np.array(v, dtype=np.complex128, copy=True) for v in (self.y, self.x))
        if y.ndim != 1 or x.ndim != 1 or not 0 < len(x) <= len(y):
            raise ValueError('Require finite 1-D arrays with 1 <= M <= N')
        if not np.isfinite(y).all() or not np.isfinite(x).all():
            raise ValueError('Nonfinite observations/reference')
        if not np.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError('alpha must be finite and nonnegative')
        if not 0 < np.vdot(x, x).real < np.inf:
            raise ValueError('Zero/overflow reference energy: exact gain is not identified')
        y.setflags(write=False); x.setflags(write=False)
        object.__setattr__(self, 'y', y); object.__setattr__(self, 'x', x)

    @property
    def M(self): return len(self.x)

    @property
    def L(self): return len(self.y)-self.M+1

    def window(self, k):
        if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or not 0 <= k < self.L:
            raise ValueError('Delay must be a legal zero-based integer')
        return self.y[k:k+self.M]


def hard_sequence(m, length):
    m = np.asarray(m, dtype=np.complex128)
    if m.shape != (length,) or not np.isfinite(m).all() or not np.isin(m, Q).all():
        raise ValueError('Expected an exact samplewise four-state hard sequence')
    return m


def quantize(m):
    m = np.asarray(m, dtype=np.complex128)
    if m.ndim != 1 or not np.isfinite(m).all(): raise ValueError('Invalid continuous sequence')
    # Alphabet order defines all ties (including zero).
    return Q[np.argmin(abs(m[:, None]-Q[None, :])**2, axis=1)]


def transition_penalty(m, alpha):
    return .5*alpha*float(np.sum(abs(np.diff(m))**2))


def exact_gain(problem, k, m):
    m = hard_sequence(m, problem.M)
    t = problem.x*m
    d = float(np.vdot(t, t).real)
    if not 0 < d < np.inf: raise ValueError('Gain denominator must be positive and finite')
    return complex(np.vdot(t, problem.window(k))/d)


def full_objective(problem, k, g, m):
    m = hard_sequence(m, problem.M)
    problem.window(k)
    if not np.isfinite(g): raise ValueError('Nonfinite gain')
    residual = problem.y.copy()
    residual[k:k+problem.M] -= g*problem.x*m
    return .5*float(np.vdot(residual, residual).real)+transition_penalty(m, problem.alpha)


def window_objective(z, x, g, m, alpha):
    residual = np.asarray(z)-g*np.asarray(x)*m
    return .5*float(np.vdot(residual, residual).real)+transition_penalty(m, alpha)


def window_plus_outside(problem, k, g, m):
    m = hard_sequence(m, problem.M)
    z = problem.window(k)
    # Separate outside slices avoid cancellation in energy subtraction.
    outside = float(np.vdot(problem.y[:k], problem.y[:k]).real+
                    np.vdot(problem.y[k+problem.M:], problem.y[k+problem.M:]).real)
    return .5*outside+window_objective(z, problem.x, g, m, problem.alpha)


@dataclass(frozen=True)
class Evaluation:
    gain: complex
    objective: float


def evaluate_hard(problem, k, m):
    m = hard_sequence(m, problem.M)
    t = problem.x*m
    d = float(np.vdot(t, t).real)
    g = exact_gain(problem, k, m)
    c = np.vdot(t, problem.window(k))
    value = .5*float(np.vdot(problem.y, problem.y).real)-float(abs(c)**2)/(2*d)
    value += transition_penalty(m, problem.alpha)
    if not np.isfinite(value): raise FloatingPointError('Nonfinite profiled objective')
    return Evaluation(g, float(value))
