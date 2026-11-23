"""Stage 5A: computational-complexity analysis of the M=320 exact GLRT and the design of
certified acceleration schemes (mathematical research + small-scale verification only).

This package does NOT modify the production GLRT / Exact QPSK Phase Sweep / B1, the Stage 4B
data / protocol, or run any large-scale M=320 profiling or formal detection experiment.  It
provides independent analysis code (``bounds_lab``, ``sweep_accel``), small-scale
verification (``verify_small``), and the research reports in ``reports/``.
"""
from __future__ import annotations

__all__ = ["bounds_lab", "sweep_accel", "verify_small"]