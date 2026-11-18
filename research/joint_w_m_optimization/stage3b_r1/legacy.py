"""Stage 3B-R1, section 2.5: explicit legacy / uncertified labelling.

Stage 3A's ``multihypothesis.bound_driven_full_prune`` is **retained unchanged** as
a historical artefact.  Its published numbers stay in ``STAGE3A_REPORT.md`` and
``stage3a_results.json`` and are not restated here.  What this module adds is a
wrapper that makes the safety level impossible to miss at the call site, so that a
later reader cannot mistake its speedup for a certified result.

Three things the wrapper does and one it deliberately does not:

* attaches ``safety_level = "legacy_uncertified"`` and a reason string to every
  result;
* records that the stop test is ``upper[k] <= best_value`` in plain float64, with
  the two consequences proven in the R1 reports -- the bound is a rounded value,
  and ``<=`` discards a window whose bound *equals* the incumbent, which can be a
  tied optimum;
* exposes the result under the same field names as the certified search so a
  paired comparison on identical inputs is a one-line change;
* it does **not** alter the algorithm, its defaults, or its output values.  Any
  behavioural change would invalidate the frozen Stage 3A numbers, which is
  precisely what section 1.2 forbids.

Use ``certified_bnb`` (Stage 3B) or the R1 candidate-certified search for any claim
about global optimality.  Use this wrapper only to measure what certification costs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..model import GainModel
from ..multihypothesis import bound_driven_full_prune
from ..segmentation import Segmentation

__all__ = ["LEGACY_SAFETY_LEVEL", "LEGACY_UNCERTAINTY_REASONS", "LegacyB1Result",
           "run_legacy_b1"]

LEGACY_SAFETY_LEVEL = "legacy_uncertified"

#: The specific reasons this implementation is not certified.  Recorded on every
#: result so the label carries its justification rather than being a bare word.
LEGACY_UNCERTAINTY_REASONS: tuple[str, ...] = (
    "the stop test `upper[k] <= best_value` compares plain float64 values; "
    "`upper[k]` is a rounded evaluation of U_1(k), so the true bound of a pruned "
    "window may exceed the incumbent",
    "the incumbent comes from the batched continuous relaxation max_phi psi_c(phi) "
    "rather than from a certified inward envelope of a verified feasible sequence",
    "the non-strict `<=` discards a window whose bound equals the incumbent, which "
    "can be a tied optimum, contradicting the documented smallest-k tie-break",
    "`_finish` selects by np.argmax over a list ordered by descending U_1, while the "
    "full-window scan selects by np.argmax over ascending k; on an exact tie these "
    "return different windows",
)


@dataclass(frozen=True)
class LegacyB1Result:
    """Stage 3A's B1 result, tagged with its safety level and the reasons for it."""

    k: int
    symbols: np.ndarray
    symbols_raw: np.ndarray
    gain: complex
    gain_gauged: complex
    gain_model: GainModel
    explained: float
    residual: float
    profile_likelihood: float
    n_windows_scored: int
    n_windows_exact_solved: int
    exact_solve_fraction: float
    pruning_ratio: float
    safety_level: str
    uncertainty_reasons: tuple
    certified: bool
    elapsed_s: float
    raw: object

    def as_dict(self) -> dict:
        return {
            "k": int(self.k),
            "explained": float(self.explained),
            "profile_likelihood": float(self.profile_likelihood),
            "n_windows_scored": int(self.n_windows_scored),
            "n_windows_exact_solved": int(self.n_windows_exact_solved),
            "exact_solve_fraction": float(self.exact_solve_fraction),
            "pruning_ratio": float(self.pruning_ratio),
            "safety_level": self.safety_level,
            "certified": False,
            "n_uncertainty_reasons": len(self.uncertainty_reasons),
            "elapsed_s": float(self.elapsed_s),
        }


def run_legacy_b1(y: np.ndarray, x: np.ndarray, seg: Segmentation,
                  gain_model: GainModel, *, sigma: float = 1.0,
                  k_global: Optional[int] = None,
                  k_true: Optional[int] = None) -> LegacyB1Result:
    """Run Stage 3A's B1 unmodified and return it with an explicit legacy label."""
    r = bound_driven_full_prune(y, x, seg, gain_model, sigma=sigma,
                                k_global=k_global, k_true=k_true)
    extra = dict(r.extra or {})
    return LegacyB1Result(
        k=int(r.k),
        symbols=np.asarray(r.symbols),
        symbols_raw=np.asarray(r.symbols_raw),
        gain=complex(r.gain),
        gain_gauged=complex(r.gain_gauged),
        gain_model=GainModel(r.gain_model),
        explained=float(r.explained),
        residual=float(r.residual),
        profile_likelihood=float(r.profile_likelihood),
        n_windows_scored=int(extra.get("n_windows_scored", r.n_windows_evaluated)),
        n_windows_exact_solved=int(r.n_windows_exact_solved),
        exact_solve_fraction=float(extra.get("exact_solve_fraction", float("nan"))),
        pruning_ratio=float(extra.get("pruning_ratio", float("nan"))),
        safety_level=LEGACY_SAFETY_LEVEL,
        uncertainty_reasons=LEGACY_UNCERTAINTY_REASONS,
        certified=False,
        elapsed_s=float(r.elapsed_s),
        raw=r,
    )
