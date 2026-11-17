"""Phase 3/4 pre-registration: freeze configurations, seeds and provenance.

Task book section 9.4 requires that configurations, SNRs, the seed manifest, the
sample size, the algorithm version, the source SHA, the input hashes, the
floating-point safety margin, the pruning rule and the statistical method all be
frozen *before* the formal test is run, and section 16.1 requires that the code
snapshot be committed before the experiment starts so that it is always possible
to say which version of the code produced which number.  Stage 3A had a recorded
timing discrepancy between its run and its final code commit; this module exists
so that Stage 3B cannot repeat it.

The workflow is therefore:

1. ``build_manifest`` is called and writes ``manifests/<name>.manifest.json``
   containing every frozen decision plus the git HEAD, the dirty/clean flag and
   the SHA-256 of every source file the experiment imports.
2. The experiment runs and records, for each record, the manifest name and the
   manifest's own SHA-256, so a result can always be traced back to the exact
   pre-registration that authorised it.
3. ``verify_manifest`` re-hashes the sources after the run and reports any file
   that changed -- "all subsequent modifications" in the task book's words.

Nothing here reads results.  A manifest cannot be edited to fit an outcome
without changing its own hash, which the results file records.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

__all__ = [
    "Manifest",
    "build_manifest",
    "git_provenance",
    "load_manifest",
    "sha256_array",
    "sha256_file",
    "verify_manifest",
]

STAGE3B_DIR = Path(__file__).resolve().parent
MANIFEST_DIR = STAGE3B_DIR / "manifests"
RESULTS_DIR = STAGE3B_DIR / "results"
FIGURES_DIR = STAGE3B_DIR / "figures"
REPORTS_DIR = STAGE3B_DIR / "reports"
CONFIGS_DIR = STAGE3B_DIR / "configs"

#: Source files whose SHA-256 must be frozen, because they determine the numbers.
#: ``stage3a_*`` is included read-only: the Stage 3B drivers import the Stage 3A
#: config helpers, so a change there would silently change Stage 3B too.
CORE_SOURCES: tuple[str, ...] = (
    "research/joint_w_m_optimization/model.py",
    "research/joint_w_m_optimization/segmentation.py",
    "research/joint_w_m_optimization/profile_likelihood.py",
    "research/joint_w_m_optimization/phase_sweep.py",
    "research/joint_w_m_optimization/exact_ml.py",
    "research/joint_w_m_optimization/fast_scan.py",
    "research/joint_w_m_optimization/multihypothesis.py",
    "research/joint_w_m_optimization/stage3b/certified.py",
    "research/joint_w_m_optimization/stage3b/exhaustive_oracle.py",
    "research/joint_w_m_optimization/stage3b/audit_algebra.py",
    "research/joint_w_m_optimization/stage3b/samplewise.py",
    "research/joint_w_m_optimization/stage3b/statistics.py",
)


def _repo_root() -> Path:
    """Walk up from this file to the directory that holds ``.git``."""
    p = STAGE3B_DIR
    for _ in range(8):
        if (p / ".git").exists():
            return p
        p = p.parent
    return STAGE3B_DIR


def sha256_file(path: Path | str) -> Optional[str]:
    """SHA-256 of a file in fixed-size chunks, or ``None`` if it does not exist."""
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    """SHA-256 over the exact bytes of an array plus its shape and dtype.

    The shape and dtype are hashed first so that two arrays with the same bytes
    but different shapes cannot collide.
    """
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(repr(a.shape).encode())
    h.update(str(a.dtype).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def git_provenance(root: Optional[Path] = None) -> dict:
    """Branch, HEAD, dirty/clean and the remote-tracking SHA -- the four facts
    section 16.1 asks for, taken from git itself rather than asserted."""
    root = Path(root) if root else _repo_root()

    def run(*args: str) -> str:
        try:
            r = subprocess.run(("git",) + args, cwd=str(root), capture_output=True,
                               text=True, timeout=60)
            return r.stdout.strip()
        except Exception as exc:                       # pragma: no cover
            return f"<error: {exc}>"

    head = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {
        "branch": run("branch", "--show-current"),
        "head": head,
        "head_subject": run("log", "-1", "--pretty=%s"),
        "dirty": bool(status),
        "dirty_files": [ln for ln in status.splitlines()][:50],
        "remote_tracking": run("rev-parse", "origin/research/joint-w-m-optimization"),
        "repository_root": str(root),
    }


@dataclass(frozen=True)
class Manifest:
    """A frozen pre-registration, with its own content hash."""

    name: str
    path: Path
    payload: dict
    sha256: str

    def to_dict(self) -> dict:
        return dict(self.payload, manifest_sha256=self.sha256)


def build_manifest(name: str, *, cells: Sequence[dict], seeds: Sequence[int],
                   snr_db: Sequence[float], n_records: int,
                   algorithm: dict, statistics_method: dict,
                   source_files: Sequence[str] = CORE_SOURCES,
                   extra: Optional[dict] = None,
                   root: Optional[Path] = None) -> Manifest:
    """Write and return a frozen manifest.  Call this *before* any experiment.

    ``cells`` is the exhaustive list of (configuration, gain model) pairs that
    will be run, so the manifest states up front how many results are expected;
    a run that produces more or fewer cells than the manifest lists is detectable.
    """
    root = Path(root) if root else _repo_root()
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    sources = {}
    for rel in source_files:
        sources[rel] = sha256_file(root / rel)

    payload = {
        "manifest_name": name,
        "schema_version": "stage3b-manifest/1",
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": ("pre-registration; written before any result was inspected and "
                    "never edited afterwards"),
        "git": git_provenance(root),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "cells": [dict(c) for c in cells],
        "n_cells_expected": len(cells),
        "seeds": [int(s) for s in seeds],
        "snr_db": [float(s) for s in snr_db],
        "n_records_per_cell": int(n_records),
        "algorithm": algorithm,
        "statistics_method": statistics_method,
        "source_sha256": sources,
        "extra": dict(extra or {}),
    }
    blob = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
    sha = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    path = MANIFEST_DIR / f"{name}.manifest.json"
    path.write_text(blob + "\n", encoding="utf-8")
    return Manifest(name=name, path=path, payload=payload, sha256=sha)


def load_manifest(name: str) -> Manifest:
    """Reload a manifest and recompute its hash (tamper-evident)."""
    path = MANIFEST_DIR / f"{name}.manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    stored = payload.pop("manifest_sha256", None)
    blob = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
    sha = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    if stored is not None and stored != sha:
        raise ValueError(f"manifest {name!r} has been edited after freezing: "
                         f"stored {stored} != recomputed {sha}")
    return Manifest(name=name, path=path, payload=payload, sha256=sha)


def verify_manifest(manifest: Manifest, root: Optional[Path] = None) -> dict:
    """Re-hash every frozen source and report what changed since freezing."""
    root = Path(root) if root else _repo_root()
    changed, missing, unchanged = [], [], []
    for rel, old in manifest.payload["source_sha256"].items():
        new = sha256_file(root / rel)
        if new is None:
            missing.append(rel)
        elif old is None:
            changed.append({"path": rel, "was": None, "now": new})
        elif new != old:
            changed.append({"path": rel, "was": old, "now": new})
        else:
            unchanged.append(rel)
    return {
        "manifest_name": manifest.name,
        "manifest_sha256": manifest.sha256,
        "n_sources": len(manifest.payload["source_sha256"]),
        "n_unchanged": len(unchanged),
        "n_changed": len(changed),
        "n_missing": len(missing),
        "changed": changed,
        "missing": missing,
        "reproducible": not changed and not missing,
    }
