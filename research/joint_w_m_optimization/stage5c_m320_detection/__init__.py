"""Stage 5C: M=320/N=3200 full-scale noncooperative detection campaign (preparation).

Independent protocol / seeds / results; reuses Stage 4A-R1 generators, detectors and the
distribution-free tolerance bound.  This round prepares (default sweep switch, frozen
protocol, seed manifest, resumable parallel runner, analysis, parallel pilot, resource
estimate); the full 16603-record formal campaign awaits author + ChatGPT authorization.
"""
from __future__ import annotations

__all__ = ["protocol", "campaign", "analysis", "pilot"]