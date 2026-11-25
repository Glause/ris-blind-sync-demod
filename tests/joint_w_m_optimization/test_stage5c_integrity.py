"""Stage 5C Campaign Integrity Fix tests (P1-01, P1-02, P2-01/02/03).

Uses a configurable fake in-process executor and small synthetic records to exercise
record-status lifecycle, block completion conditions, retry-only-failed, SHA256 verification
at resume and analysis, admission protection, dynamic T_exact width, and family-wise fields.
No formal M=320 campaign is run.
"""
from __future__ import annotations

import numpy as np
import pytest

from research.joint_w_m_optimization.stage5c_m320_detection import analysis as AN
from research.joint_w_m_optimization.stage5c_m320_detection import campaign as CM
from research.joint_w_m_optimization.stage5c_m320_detection import protocol as P

CONTROL = {"fail_seeds": set(), "uncert_seeds": set()}
LAST_SPECS = []


def _rec(spec, status, cert, t_exact="1/2"):
    base = {"seed": spec["seed"], "hyp": spec["hyp"], "family": spec["family"],
            "i": spec["i"], "M": spec["M"], "N": spec["N"], "snr": spec["snr"],
            "mode": spec["mode"], "rep": spec["rep"],
            "record_status": status, "certification_status": cert,
            "n_retries": spec.get("n_retries", 0)}
    if status == "FAILED":
        base.update(error="SyntheticError: boom")
        return base
    base.update(y_sha256="a" * 64, x_sha256="b" * 64, T_exact=t_exact, T=0.5, rho=0.1,
                k_hat=0, safety_level="certified_exact_original_input",
                degenerate_flags=[], n_windows_scored=10, n_windows_exact_solved=3,
                n_windows_valid_pruned=7, n_inner_uncertified=0,
                stats={n: 0.5 for n in ("matched_filter", "energy_detector", "glrt_T",
                                        "glrt_rho", "genie_phase_aware")},
                glrt_wall_s=0.01, timings_s={}, sweep_impl_requested="accelerated",
                sweep_impl_selected="accelerated", sweep_impl_used="accelerated",
                sweep_counters={"n_blocks": 3 * spec["M"]},
                n_accelerated_sweep_calls=3, n_reference_sweep_calls=0,
                n_tightness_certificate_calls=0, error=None)
    if spec["hyp"] == "h1":
        base.update(k_true=0, delay_correct=True, delay_abs_err=0, ser=0.0,
                    whole_frame=True, m_true_samplewise=[1 + 0j] * spec["M"])
    return base


class _FakeExec:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def map(self, fn, specs):
        LAST_SPECS.clear()
        LAST_SPECS.extend(specs)
        out = []
        for s in specs:
            if s["seed"] in CONTROL["fail_seeds"]:
                out.append(_rec(s, "FAILED", "FAILED"))
            elif s["seed"] in CONTROL["uncert_seeds"]:
                out.append(_rec(s, "UNCERTIFIED", "UNRESOLVED"))
            else:
                out.append(_rec(s, "SUCCESS", "CERTIFIED_UNIQUE"))
        return out


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(CM, "CKPT_DIR", tmp_path / "ckpt")
    monkeypatch.setattr(CM, "PROGRESS_PATH", tmp_path / "prog.json")
    monkeypatch.setattr(CM, "ProcessPoolExecutor", _FakeExec)
    CONTROL["fail_seeds"] = set()
    CONTROL["uncert_seeds"] = set()
    LAST_SPECS.clear()
    return P.build_protocol()["protocol_sha256"]


def _specs(ph, seeds=(11, 22, 33)):
    return [{"seed": s, "hyp": "h0", "family": "h0calib", "i": i, "M": 320, "N": 3200,
             "snr": None, "mode": None, "rep": None, "sweep_impl": "accelerated"}
            for i, s in enumerate(seeds)]


def _prog(ph):
    return {"protocol_sha256": ph, "blocks": {}}


# ---------------------------------------------------------------- P1-01
def test_one_failure_marks_partial_and_keeps_success(env):
    ph = env
    recs = _specs(ph)
    CONTROL["fail_seeds"] = {22}
    prog = _prog(ph)
    e = CM.run_block("b0", "h0calib", recs, ph, prog, workers=2)
    assert e["status"] == "partial" and e["n_failed"] == 1
    with np.load(CM.CKPT_DIR / "b0.npz", allow_pickle=False) as z:
        st = z["record_status"]
    assert list(st) == ["SUCCESS", "FAILED", "SUCCESS"]


def test_retry_only_failed_then_complete(env):
    ph = env
    recs = _specs(ph)
    CONTROL["fail_seeds"] = {22}
    prog = _prog(ph)
    CM.run_block("b0", "h0calib", recs, ph, prog, workers=2)
    CONTROL["fail_seeds"] = set()
    e = CM.run_block("b0", "h0calib", recs, ph, prog, workers=2)
    assert [s["seed"] for s in LAST_SPECS] == [22]      # only the failed record retried
    assert e["status"] == "complete"
    with np.load(CM.CKPT_DIR / "b0.npz", allow_pickle=False) as z:
        assert int(z["n_retries"][1]) == 1
        assert list(z["record_status"]) == ["SUCCESS"] * 3


def test_retry_still_failed_not_complete(env):
    ph = env
    recs = _specs(ph)
    CONTROL["fail_seeds"] = {22}
    prog = _prog(ph)
    CM.run_block("b0", "h0calib", recs, ph, prog, workers=2)
    e = CM.run_block("b0", "h0calib", recs, ph, prog, workers=2)
    assert e["status"] == "partial"


def test_uncertified_blocked_not_retried(env):
    ph = env
    recs = _specs(ph)
    CONTROL["uncert_seeds"] = {22}
    prog = _prog(ph)
    e = CM.run_block("b0", "h0calib", recs, ph, prog, workers=2)
    assert e["status"] == "blocked" and e["n_uncertified"] == 1
    LAST_SPECS.clear()
    e2 = CM.run_block("b0", "h0calib", recs, ph, prog, workers=2)
    assert LAST_SPECS == []                              # UNCERTIFIED not auto-retried
    assert e2["status"] == "blocked"
    with np.load(CM.CKPT_DIR / "b0.npz", allow_pickle=False) as z:
        assert str(z["cert_status"][1]) == "UNRESOLVED"  # original result preserved


def _admission(env, monkeypatch, recs, mutate=None):
    ph = env
    prog = _prog(ph)
    CM.run_block("b0", "h0calib", recs, ph, prog, workers=2)
    if mutate:
        mutate(CM.CKPT_DIR / "b0.npz", prog)
    monkeypatch.setattr(AN, "block_specs", lambda proto: [("b0", "h0calib", recs)])
    monkeypatch.setattr(AN, "_load_progress", lambda: prog)
    return AN.load_all()


def test_failed_record_rejected_by_analysis(env, monkeypatch):
    CONTROL["fail_seeds"] = {22}
    with pytest.raises(CM.IntegrityError):
        _admission(env, monkeypatch, _specs(env))


def test_uncertified_record_rejected_by_analysis(env, monkeypatch):
    CONTROL["uncert_seeds"] = {22}
    with pytest.raises(CM.IntegrityError):
        _admission(env, monkeypatch, _specs(env))


def test_tied_min_k_accepted_by_analysis(env, monkeypatch):
    ph = env
    recs0 = _specs(ph)
    recs1 = [dict(s, family="h0test") for s in _specs(ph, seeds=(44, 55, 66))]
    recsH = [{"seed": s, "hyp": "h1", "family": "h1", "i": i, "M": 320, "N": 3200,
              "snr": 0.0, "mode": "samplewise", "rep": i, "sweep_impl": "accelerated"}
             for i, s in enumerate((77, 88, 99))]
    prog = _prog(ph)

    class TiedExec(_FakeExec):
        def map(self, fn, specs):
            LAST_SPECS.clear()
            LAST_SPECS.extend(specs)
            return [_rec(s, "SUCCESS", "CERTIFIED_TIED_MIN_K") for s in specs]
    orig = CM.ProcessPoolExecutor
    CM.ProcessPoolExecutor = TiedExec
    try:
        CM.run_block("b0", "h0calib", recs0, ph, prog, workers=2)
        CM.run_block("b1", "h0test", recs1, ph, prog, workers=2)
        CM.run_block("b2", "h1", recsH, ph, prog, workers=2)
    finally:
        CM.ProcessPoolExecutor = orig
    monkeypatch.setattr(AN, "block_specs",
                        lambda proto: [("b0", "h0calib", recs0), ("b1", "h0test", recs1),
                                       ("b2", "h1", recsH)])
    monkeypatch.setattr(AN, "_load_progress", lambda: prog)
    data = AN.load_all()
    assert data["calib"].shape[0] == 3 and data["h1"]["snr"].size == 3


def test_missing_record_rejected(env, monkeypatch):
    def mutate(path, prog):
        with np.load(path, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        d["seeds"] = d["seeds"][:2]
        np.savez_compressed(path, **d)
        prog["blocks"]["b0"]["sha256"] = CM._sha_file(path)
    with pytest.raises(CM.IntegrityError):
        _admission(env, monkeypatch, _specs(env), mutate)


def test_duplicate_seed_rejected(env, monkeypatch):
    def mutate(path, prog):
        with np.load(path, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        d["seeds"][2] = d["seeds"][0]
        np.savez_compressed(path, **d)
        prog["blocks"]["b0"]["sha256"] = CM._sha_file(path)
    with pytest.raises(CM.IntegrityError):
        _admission(env, monkeypatch, _specs(env), mutate)


# ---------------------------------------------------------------- P1-02
def test_normal_sha_verify(env):
    ph = env
    recs = _specs(ph)
    prog = _prog(ph)
    e = CM.run_block("b0", "h0calib", recs, ph, prog, workers=2)
    assert CM.verify_checkpoint("b0", e, ph, 3).exists()


def test_corrupt_npz_resume_raises(env):
    ph = env
    recs = _specs(ph)
    prog = _prog(ph)
    CM.run_block("b0", "h0calib", recs, ph, prog, workers=2)
    p = CM.CKPT_DIR / "b0.npz"
    b = bytearray(p.read_bytes())
    b[len(b) // 2] ^= 0xFF
    p.write_bytes(bytes(b))
    with pytest.raises(CM.IntegrityError):
        CM.run_block("b0", "h0calib", recs, ph, prog, workers=2)


def test_corrupt_npz_analysis_raises(env, monkeypatch):
    def mutate(path, prog):
        b = bytearray(path.read_bytes())
        b[len(b) // 2] ^= 0xFF
        path.write_bytes(bytes(b))
    with pytest.raises(CM.IntegrityError):
        _admission(env, monkeypatch, _specs(env), mutate)


def test_deleted_checkpoint_analysis_raises(env, monkeypatch):
    def mutate(path, prog):
        path.unlink()
    with pytest.raises(CM.IntegrityError):
        _admission(env, monkeypatch, _specs(env), mutate)


def test_manifest_sha_mismatch_raises(env, monkeypatch):
    def mutate(path, prog):
        prog["blocks"]["b0"]["sha256"] = "0" * 64
    with pytest.raises(CM.IntegrityError):
        _admission(env, monkeypatch, _specs(env), mutate)


def test_protocol_hash_mismatch_raises(env, monkeypatch):
    def mutate(path, prog):
        prog["blocks"]["b0"]["protocol_sha256"] = "f" * 64
    with pytest.raises(CM.IntegrityError):
        _admission(env, monkeypatch, _specs(env), mutate)


def test_partial_hash_ok_recovers(env):
    ph = env
    recs = _specs(ph)
    CONTROL["fail_seeds"] = {22}
    prog = _prog(ph)
    CM.run_block("b0", "h0calib", recs, ph, prog, workers=2)
    CONTROL["fail_seeds"] = set()
    e = CM.run_block("b0", "h0calib", recs, ph, prog, workers=2)
    assert e["status"] == "complete"


def test_partial_hash_bad_forbids_recovery(env):
    ph = env
    recs = _specs(ph)
    CONTROL["fail_seeds"] = {22}
    prog = _prog(ph)
    CM.run_block("b0", "h0calib", recs, ph, prog, workers=2)
    p = CM.CKPT_DIR / "b0.npz"
    b = bytearray(p.read_bytes())
    b[len(b) // 2] ^= 0xFF
    p.write_bytes(bytes(b))
    CONTROL["fail_seeds"] = set()
    with pytest.raises(CM.IntegrityError):
        CM.run_block("b0", "h0calib", recs, ph, prog, workers=2)


# ---------------------------------------------------------------- P2-03
def test_long_T_exact_not_truncated(env):
    ph = env
    recs = _specs(ph, seeds=(11,))
    long_t = "1234567890" * 150          # 1500 chars > 1024
    class LongExec(_FakeExec):
        def map(self, fn, specs):
            return [_rec(s, "SUCCESS", "CERTIFIED_UNIQUE", t_exact=long_t) for s in specs]
    import research.joint_w_m_optimization.stage5c_m320_detection.campaign as C
    orig = C.ProcessPoolExecutor
    C.ProcessPoolExecutor = LongExec
    try:
        CM.run_block("b0", "h0calib", recs, ph, _prog(ph), workers=1)
    finally:
        C.ProcessPoolExecutor = orig
    with np.load(CM.CKPT_DIR / "b0.npz", allow_pickle=False) as z:
        assert str(z["T_exact"][0]) == long_t
        assert z["T_exact"].dtype.kind == "U"


# ---------------------------------------------------------------- P2-02
def test_family_wise_full_fields():
    rng = np.random.default_rng(0)
    calib = rng.normal(size=(200, 5)) ** 2
    from research.joint_w_m_optimization.stage4_detection_r1.threshold_calibration import (
        bonferroni_alpha, calibrate_threshold)
    afw = bonferroni_alpha(0.05, 5)
    fw = calibrate_threshold(calib[:, 0], 0.001, confidence=1 - afw)
    assert fw["status"] == "INSUFFICIENT_CALIBRATION"
    assert fw["eta"] is None and fw.get("achieved_confidence") is None
    assert fw["minimum_n_required"] == 4603
    fw2 = calibrate_threshold(calib[:, 0], 0.05, confidence=1 - afw)
    for k in ("status", "rank", "eta", "achieved_confidence", "achieved_tail_probability",
              "rank_is_sample_max"):
        assert k in fw2


# ------------------------------------------- block completion gate (2.2)
def _run_with(env, monkeypatch, exec_cls):
    ph = env
    recs = _specs(ph)
    orig = CM.ProcessPoolExecutor
    CM.ProcessPoolExecutor = exec_cls
    try:
        return CM.run_block("b0", "h0calib", recs, ph, _prog(ph), workers=2)
    finally:
        CM.ProcessPoolExecutor = orig


def test_success_but_cert_outside_allowed_not_complete(env, monkeypatch):
    class BadCert(_FakeExec):
        def map(self, fn, specs):
            return [_rec(s, "SUCCESS", "UNRESOLVED") for s in specs]
    e = _run_with(env, monkeypatch, BadCert)
    assert e["status"] != "complete"
    assert "cert_status_outside_allowed" in e["completion_violations"]


def test_success_but_nan_stats_not_complete(env, monkeypatch):
    class NanStats(_FakeExec):
        def map(self, fn, specs):
            out = []
            for s in specs:
                r = _rec(s, "SUCCESS", "CERTIFIED_UNIQUE")
                r["stats"] = {k: float("nan") for k in r["stats"]}
                out.append(r)
            return out
    e = _run_with(env, monkeypatch, NanStats)
    assert e["status"] != "complete"
    assert "incomplete_statistics" in e["completion_violations"]


def test_success_but_seed_mismatch_not_complete(env, monkeypatch):
    class BadSeed(_FakeExec):
        def map(self, fn, specs):
            out = []
            for s in specs:
                r = _rec(s, "SUCCESS", "CERTIFIED_UNIQUE")
                r["seed"] = s["seed"] + 999
                out.append(r)
            return out
    e = _run_with(env, monkeypatch, BadSeed)
    assert e["status"] != "complete"
    assert "seed_missing_or_mismatch" in e["completion_violations"]


# ---------------------------------------------------------------- P2-01
def test_route_counts_consistent_small_M():
    rng = np.random.default_rng(1)
    M, N = 8, 24
    y = (rng.normal(size=N) + 1j * rng.normal(size=N)) / np.sqrt(2)
    x = np.exp(1j * np.pi * (np.arange(M) ** 2) / M)
    spec = {"seed": 5, "hyp": "h0", "family": "h0calib", "i": 0, "M": M, "N": N,
            "snr": None, "mode": None, "rep": None, "sweep_impl": "accelerated"}
    rec = CM.measure_one(spec)
    assert rec["sweep_impl_requested"] == "accelerated"
    assert rec["sweep_impl_selected"] == "accelerated"
    certified = rec["n_windows_exact_solved"] - rec["n_inner_uncertified"]
    assert (rec["n_accelerated_sweep_calls"] + rec["n_reference_sweep_calls"]
            + rec["n_tightness_certificate_calls"]) == certified
    assert rec["n_accelerated_sweep_calls"] == rec["sweep_counters"]["n_blocks"] // M
    assert rec["n_reference_sweep_calls"] == 0