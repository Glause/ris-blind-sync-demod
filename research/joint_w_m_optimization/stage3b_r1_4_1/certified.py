"""Stage 3B-R1.4.1: a safe wrapper over R1.4, gated by the extended contract.

R1.4 is not modified and its arithmetic is not changed.  On a supported platform this
wrapper returns **exactly** R1.4's numbers -- the only difference is that certification is
now refused on an unverified architecture, on a machine whose ``np.subtract``/``np.divide``
round the wrong way, or whose ``float(Fraction)`` ties away from zero instead of to even.

That equality is a testable claim, not an intention: ``test_r141_preserves_r14_numbers``
compares every numeric field against a direct R1.4 call on the same record.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..stage3b_r1_4.certified import R14Result, certified_bnb_r1_4
from ..stage3b_r1_4.environment import EnvironmentError
from .environment import R141Contract, assert_certifiable, run_environment_contract

__all__ = [
    "R141Result",
    "certified_bnb_r1_4_1",
]


@dataclass(frozen=True)
class R141Result:
    """R1.4's result, unchanged, plus the extended environment contract."""

    r14: R14Result
    environment_r1_4_1: dict

    # -- passthroughs so callers need not reach into .r14 --
    @property
    def k(self) -> int:
        return self.r14.k

    @property
    def symbols(self):
        return self.r14.symbols

    @property
    def status(self) -> str:
        return self.r14.status

    @property
    def safety_level(self) -> str:
        return self.r14.safety_level

    @property
    def explained_exact(self) -> str:
        return self.r14.explained_exact

    @property
    def explained(self) -> float:
        return self.r14.r13.explained

    @property
    def explained_abs_err(self) -> float:
        return self.r14.explained_abs_err

    @property
    def gain(self):
        return self.r14.gain

    @property
    def gain_gauged(self):
        return self.r14.gain_gauged

    @property
    def solved_windows(self):
        return self.r14.solved_windows

    @property
    def timings_s(self) -> dict:
        return self.r14.timings_s

    @property
    def tied_ks(self):
        return self.r14.tied_ks

    @property
    def residual_lo(self) -> float:
        return self.r14.residual_lo

    @property
    def residual_hi(self) -> float:
        return self.r14.residual_hi

    @property
    def r13(self):
        return self.r14.r13

    @property
    def sweep_impl(self) -> str:
        return self.r14.r13.sweep_impl

    @property
    def sweep_counters(self) -> dict:
        return self.r14.r13.sweep_counters


def certified_bnb_r1_4_1(y, x, seg, gain_model, *,
                         allow_exact_enumeration: bool = False,
                         max_exact_B: int = 8,
                         allow_exact_sweep: bool = True,
                         sweep_impl: str = "reference",
                         sweep_counters: Optional[dict] = None,
                         contract: Optional[R141Contract] = None) -> R141Result:
    """R1.4's certified search, gated by the full R1.4.1 contract.

    Raises :class:`EnvironmentError` if the platform or any numeric gate fails, and
    ``CertificationError`` if the input does.  Neither is downgraded to a certified result,
    and R1.4 is never reached when the contract is unsatisfied.
    """
    c = assert_certifiable(contract)
    r14 = certified_bnb_r1_4(y, x, seg, gain_model,
                             allow_exact_enumeration=allow_exact_enumeration,
                             max_exact_B=max_exact_B,
                             allow_exact_sweep=allow_exact_sweep,
                             sweep_impl=sweep_impl, sweep_counters=sweep_counters,
                             contract=c.r14)
    return R141Result(r14=r14, environment_r1_4_1=c.as_dict())