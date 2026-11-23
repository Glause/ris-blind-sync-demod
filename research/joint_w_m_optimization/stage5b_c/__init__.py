"""Stage 5B-C: production exact-sweep acceleration (C1+C2), equivalence & diagnostics.

Production code lives in stage3b_r1_2/exact_phase_sweep_accel.py (new) with the reference
stage3b_r1_2/exact_phase_sweep.py untouched; selection via sweep_impl (default "reference")
threaded through solve_inner -> certified_bnb_r1_3 -> r1_4 -> r1_4_1 -> glrt_detect.
This package holds the independent verification / diagnostic scripts and results.
"""
from __future__ import annotations

__all__ = ["equivalence", "scaling", "frozen_diagnostic"]