"""Stage 4B-R1-Fix P2-03: independent checkpoint SHA256 audit.

Records, for every frozen Stage 4B artefact (checkpoints, protocol, seed manifest,
analysis JSON), the relative path, byte size, **content SHA256**, data category and
geometry.  It then compares each file's content SHA256 against the SAME file at the
Stage 4B baseline commit (83a70c38) to confirm nothing was modified.

The SHA256 is computed from the actual file bytes (``hashlib.sha256``), NOT a Git blob
SHA (which is SHA1 over ``"blob <len>\\0<content>"`` and is a different thing).  The
baseline content is retrieved with ``git show <commit>:<path>`` and hashed identically.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from ..stage4b_detection import protocol as P
from ..stage4b_detection.campaign import CKPT_DIR

__all__ = ["BASELINE_COMMIT", "audit_checkpoints"]

BASELINE_COMMIT = "83a70c38140a333f6b68d65ee7ebd1bab0229b20"
REPO_ROOT = Path(__file__).resolve().parents[3]


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _baseline_sha256(rel_path: str):
    try:
        out = subprocess.run(
            ("git", "show", f"{BASELINE_COMMIT}:{rel_path}"),
            capture_output=True, cwd=str(REPO_ROOT), timeout=120, check=True)
        return _sha256_bytes(out.stdout), len(out.stdout)
    except subprocess.CalledProcessError:
        return None, None


def _category(name: str) -> str:
    if "_h0calib_" in name:
        return "h0_calibration"
    if "_h0test_" in name:
        return "h0_test"
    if "_h1_" in name:
        return "h1_signal"
    return "other"


def _geometry(name: str) -> str:
    # block ids look like M8_N24_h0calib_000 / M32_N160_h1_uniform_short_p4.0_000
    parts = name.split("_")
    if len(parts) >= 2 and parts[0].startswith("M") and parts[1].startswith("N"):
        return f"{parts[0]}_{parts[1]}"
    return "unknown"


def audit_checkpoints(write: bool = True) -> dict:
    entries = []

    def _entry(path, category, geometry, normalize_le):
        rel = path.relative_to(REPO_ROOT).as_posix()
        cur = path.read_bytes()
        cur_sha_raw = _sha256_bytes(cur)
        # Windows checkout uses CRLF for TEXT files; git blobs store LF.  Normalize line
        # endings ONLY for text so the comparison reflects content, not the checkout
        # convention.  BINARY checkpoints must be compared as-is (a \r\n byte sequence in
        # binary data is NOT a line ending and must not be altered).
        if normalize_le:
            cur_lf = cur.replace(b"\r\n", b"\n")
            cur_sha_cmp = _sha256_bytes(cur_lf)
            crlf = cur != cur_lf
        else:
            cur_sha_cmp = cur_sha_raw
            crlf = False
        base_sha, base_size = _baseline_sha256(rel)
        return {
            "relative_path": rel, "size_bytes": len(cur),
            "sha256": cur_sha_raw, "sha256_compared": cur_sha_cmp,
            "crlf_checkout": crlf,
            "category": category, "geometry": geometry,
            "baseline_commit": BASELINE_COMMIT, "baseline_sha256": base_sha,
            "baseline_size_bytes": base_size,
            "unmodified": (base_sha == cur_sha_cmp),
        }

    # checkpoints (binary -- compared as-is)
    for path in sorted(CKPT_DIR.glob("*.npz")):
        entries.append(_entry(path, _category(path.stem), _geometry(path.stem), False))
    # frozen protocol / manifest / analysis JSON (text -- CRLF normalized)
    for fname in ("stage4b_protocol.json", "seed_manifest.json", "stage4b_analysis.json"):
        path = P.RESULTS_DIR / fname
        if path.exists():
            entries.append(_entry(path, "frozen_artifact", "all", True))
    n_modified = sum(not e["unmodified"] for e in entries)
    n_missing_baseline = sum(e["baseline_sha256"] is None for e in entries)
    result = {
        "stage": "4B-R1-Fix-checkpoint-audit",
        "baseline_commit": BASELINE_COMMIT,
        "hash_algorithm": "SHA256 of file content (NOT git blob SHA1)",
        "line_ending_note": ("TEXT artefacts are compared after CRLF->LF normalization because the "
                             "Windows working tree uses CRLF while git blobs store LF; BINARY "
                             "checkpoints are compared as-is (never line-ending normalized). "
                             "'sha256' is the literal working-tree hash; 'sha256_compared' is used "
                             "for the unmodified comparison."),
        "n_files": len(entries),
        "n_checkpoints": sum(e["category"] != "frozen_artifact" for e in entries),
        "n_unmodified": sum(e["unmodified"] for e in entries),
        "n_modified": n_modified,
        "n_missing_in_baseline": n_missing_baseline,
        "all_unmodified": n_modified == 0 and n_missing_baseline == 0,
        "entries": entries,
    }
    if write:
        out = Path(__file__).resolve().parent / "results"
        out.mkdir(parents=True, exist_ok=True)
        (out / "checkpoint_sha256_audit.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    r = audit_checkpoints()
    print(f"files={r['n_files']} unmodified={r['n_unmodified']} modified={r['n_modified']} "
          f"missing_baseline={r['n_missing_in_baseline']} all_unmodified={r['all_unmodified']}")