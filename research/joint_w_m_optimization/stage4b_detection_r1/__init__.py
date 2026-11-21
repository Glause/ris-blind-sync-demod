"""Stage 4B-R1: offline audit and stratified analysis of the frozen Stage 4B experiment.

This package does **not** re-run the detection experiment, regenerate H0/H1 records,
overwrite checkpoints, or change the GLRT / Exact QPSK Phase Sweep / B1 / threshold rules
/ frozen protocol (sha256 89996c18...).  It only reads the existing checkpoints and the
stored ``stage4b_analysis.json`` and performs:

* ``audit``       -- data-integrity and statistical audit (Task A);
* ``stratified``  -- geometry x SNR x modulation-mode stratification (Task B);
* ``paired_stats``-- Newcombe score CI for paired differences + Holm correction (Task C);
* ``figures``     -- IEEE SPL double-column figures (Task D);
* ``m320_bottleneck`` -- M=320 cost bottleneck summary -> Stage 5 issue list (Task E).

All outputs are deterministically rebuildable from the existing checkpoints.
"""
from __future__ import annotations

__all__ = ["audit", "stratified", "paired_stats", "figures", "m320_bottleneck"]