"""Stage 4A-R1 tests: the twenty categories of task book section 7, plus the dtype gate.

Core mathematical tests keep an **independent exact reference**: correlations lifted from
the raw binary64 ``x, y`` in ``Fraction`` and QPSK sequences enumerated explicitly.  The
binomial tail and the tolerance rank are checked against an exact rational summation, not
against another float implementation.

The random-stream tests verify *provenance by replay*: each quantity is regenerated from
its own spawned child and must match the record exactly.  That is stronger than checking
that two records differ, and it is what shows the five quantities really come from five
generators.  It is not, and is not claimed to be, a proof of statistical independence.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import itertools
import math
import sys
from fractions import Fraction

import numpy as np
import pytest

from research.joint_w_m_optimization.model import (
    QPSK_ALPHABET, GainModel, lfm_reference, num_legal_windows,
)
from research.joint_w_m_optimization.segmentation import Segmentation
from research.joint_w_m_optimization.stage3b_r1_1.exact_rational import QPSK_GAUSSIAN, fr
from research.joint_w_m_optimization.stage3b_r1_2.exact_phase_sweep import (
    exact_complex_window_optimum_sweep,
)
from research.joint_w_m_optimization.stage3b_r1_2.exact_rational import (
    exact_correlation_row, exact_e_x,
)
from research.joint_w_m_optimization.stage3b_r1_3.certified_bnb import (
    CERTIFIED_TIED_MIN_K, CERTIFIED_UNIQUE, UNRESOLVED,
)
from research.joint_w_m_optimization.stage3b_r1_4_1.environment import (
    EnvironmentError, assert_certifiable, check_fraction_tie_directions,
    check_subtract_divide_rounding, run_environment_contract,
)
from research.joint_w_m_optimization.stage4_detection_r1 import simulation as sim
from research.joint_w_m_optimization.stage4_detection_r1 import threshold_calibration as tc
from research.joint_w_m_optimization.stage4_detection_r1.baselines import (
    DETECTOR_NAMES, energy_detector_statistic, full_window_exact_glrt,
    genie_phase_aware_statistic, matched_filter_statistic,
)
from research.joint_w_m_optimization.stage4_detection_r1.glrt import (
    DECISION_H0, DECISION_H1, DECISION_UNRESOLVED, UnsupportedInputDtype, gauge_align,
    glrt_detect, known_variance_decision, receiver_segmentation, rho_interval,
    unknown_variance_decision, validate_input_dtype,
)

SEEDS = {"h1": 20262001, "h0": 20262002, "gauge": 20262003, "weak": 20262004,
         "calib": 20262005, "test": 20262006, "enum": 20262007, "mode": 20262008}
CERTIFIED = (CERTIFIED_UNIQUE, CERTIFIED_TIED_MIN_K)


@pytest.fixture(scope="module")
def contract():
    return run_environment_contract()


def _enum_glrt(y, x):
    """Independent oracle: every delay x every QPSK sequence, in exact Fractions."""
    M, N = x.size, y.size
    L = num_legal_windows(N, M)
    e_x = exact_e_x(x)
    seg = receiver_segmentation(M)
    best, best_k, best_m = Fraction(-1), None, None
    for k in range(L):
        c = exact_correlation_row(y, x, seg, k)
        for digits in itertools.product(range(4), repeat=M):
            re = im = Fraction(0)
            for r, d in enumerate(digits):
                bx, by = QPSK_GAUSSIAN[d]
                a, b = c[r]
                re += bx * a + by * b
                im += bx * b - by * a
            j = (re * re + im * im) / e_x
            if j > best:
                best, best_k = j, k
                best_m = np.array([QPSK_ALPHABET[d] for d in digits], dtype=np.complex128)
    return best, best_k, best_m


def _exact_norm2(y):
    return sum((fr(v.real) ** 2 + fr(v.imag) ** 2 for v in y), Fraction(0))


# ======================================================================
# 1-3. random substreams: reproducibility, distinct keys, per-quantity provenance
# ======================================================================
def test_cat1_same_root_seed_gives_identical_h1_record():
    a = sim.h1_record(16, 80, snr_db=4.0, mode="nonuniform", seed=SEEDS["h1"])
    b = sim.h1_record(16, 80, snr_db=4.0, mode="nonuniform", seed=SEEDS["h1"])
    assert np.array_equal(a[0], b[0]), "y must be bit-identical"
    assert np.array_equal(a[1], b[1])
    ta, tb = a[2], b[2]
    assert ta.k_true == tb.k_true and ta.g_true == tb.g_true
    assert ta.gain_phase_rad == tb.gain_phase_rad
    assert np.array_equal(ta.m_true_samplewise, tb.m_true_samplewise)
    assert ta.true_lengths == tb.true_lengths
    c = sim.h1_record(16, 80, snr_db=4.0, mode="nonuniform", seed=SEEDS["h1"] + 1)
    assert not np.array_equal(a[0], c[0])


def test_cat2_spawn_keys_are_distinct_and_recorded():
    gens, prov, root = sim.spawn_streams(SEEDS["h1"])
    assert len(prov) == 5
    keys = [p.spawn_key for p in prov]
    assert len(set(keys)) == len(keys), "spawn keys must not repeat"
    assert keys == [(0,), (1,), (2,), (3,), (4,)]
    assert [p.name for p in prov] == list(sim.STREAM_NAMES)
    assert {p.bit_generator for p in prov} == {"PCG64"}
    assert all(p.entropy == SEEDS["h1"] for p in prov)
    assert root["n_children_spawned"] == 5
    assert root["spawn_key"] == []
    # the provenance travels with the record into the manifest
    _, _, tr = sim.h1_record(8, 40, snr_db=0.0, mode="samplewise", seed=SEEDS["h1"])
    assert [p.spawn_key for p in tr.streams] == keys
    d = tr.as_dict()
    assert d["streams"][0]["spawn_key"] == [0]
    assert d["root_seed_sequence"]["scheme"].startswith("np.random.SeedSequence")


def test_cat3_each_quantity_comes_from_its_own_substream_by_replay():
    """Replay each child independently and require an exact match to the record.

    This is the test that shows the five quantities really use five generators.  If any
    two shared a stream, replaying them separately would not reproduce the record.
    """
    M, N, seed = 16, 80, SEEDS["h1"]
    y, x, tr = sim.h1_record(M, N, snr_db=5.0, mode="nonuniform", seed=seed)
    gens, _, _ = sim.spawn_streams(seed)

    seg = sim.random_segmentation(M, "nonuniform", gens["segmentation"])
    assert tuple(seg.lengths) == tr.true_lengths
    b = QPSK_ALPHABET[gens["state"].integers(0, 4, size=seg.B)]
    assert np.array_equal(b, tr.true_block_states)
    k = int(gens["delay"].integers(0, tr.L))
    assert k == tr.k_true
    theta = float(gens["gain"].uniform(0.0, 2.0 * np.pi))
    assert theta == tr.gain_phase_rad
    s = math.sqrt(tr.sigma2 / 2.0)
    w = s * (gens["noise"].standard_normal(N) + 1j * gens["noise"].standard_normal(N))
    mean = np.zeros(N, dtype=np.complex128)
    mean[k:k + M] = x * tr.m_true_samplewise
    assert np.array_equal(tr.g_true * mean + w, y), "full replay must reproduce y exactly"

    # the gain amplitude follows the frozen SNR definition exactly
    assert tr.gain_amplitude == pytest.approx(math.sqrt(tr.sigma2) * 10 ** (tr.snr_db / 20))
    assert abs(tr.g_true) ** 2 / tr.sigma2 == pytest.approx(10 ** (tr.snr_db / 10), rel=1e-12)


def test_cat3b_old_stream_reuse_defect_is_reproducible_and_gone():
    """Demonstrate the Stage 4A defect, then show the new generator does not have it.

    In Stage 4A the gain phase was the FIRST uniform of ``default_rng(seed)`` -- the same
    stream position the segmentation draws had already consumed.  That identity is the
    defect.  It must hold for the old module (kept as history) and fail for the new one.
    """
    from research.joint_w_m_optimization.stage4_detection import simulation as old
    seed = SEEDS["h1"]
    _, _, told = old.h1_record(8, 40, snr_db=6.0, mode="nonuniform", seed=seed)
    first_uniform = float(np.random.default_rng(seed).uniform(0.0, 2.0 * np.pi))
    old_phase = math.atan2(told.g_true.imag, told.g_true.real) % (2 * np.pi)
    assert old_phase == pytest.approx(first_uniform, abs=1e-12), (
        "precondition: the old generator really did reuse the stream")
    _, _, tnew = sim.h1_record(8, 40, snr_db=6.0, mode="nonuniform", seed=seed)
    new_phase = tnew.gain_phase_rad
    assert new_phase != pytest.approx(first_uniform, abs=1e-12), (
        "the new gain phase must NOT be the first uniform of default_rng(seed)")
    # and the new phase is the first uniform of its OWN spawned child
    gens, _, _ = sim.spawn_streams(seed)
    assert new_phase == float(gens["gain"].uniform(0.0, 2.0 * np.pi))


def test_cat3c_simulate_record_is_not_used_by_the_new_generator():
    """Structural check: the module must neither import nor call simulate_record.

    Calling it would re-initialise a generator from the same seed and reintroduce the
    stream reuse this revision exists to remove, so the absence is enforced on the AST
    rather than trusted to a comment.
    """
    src = inspect.getsource(sim)
    tree = ast.parse(src)
    calls = [n.func.id for n in ast.walk(tree)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    assert "simulate_record" not in calls
    attr_calls = [n.func.attr for n in ast.walk(tree)
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    assert "simulate_record" not in attr_calls
    imports = [a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
               for a in n.names]
    assert "simulate_record" not in imports


def test_cat4_h0_and_h1_seeds_do_not_overlap():
    M, N = 8, 40
    h0 = [sim.seed_for("stage4a_r1", "h0calib", M, N, i) for i in range(80)]
    h0t = [sim.seed_for("stage4a_r1", "h0test", M, N, i) for i in range(80)]
    h1 = [sim.seed_for("stage4a_r1", "h1", M, N, m, s, i)
          for m in sim.SEGMENTATION_MODES for s in (-6.0, 0.0, 8.0) for i in range(2)]
    assert len(set(h0)) == 80 and len(set(h0t)) == 80 and len(set(h1)) == len(h1)
    assert not (set(h0) & set(h0t)), "calibration and test must be disjoint"
    assert not (set(h0) & set(h1)) and not (set(h0t) & set(h1))
    # H0 noise is reproducible and has the stated power convention
    y1, i1 = sim.h0_record(M, N, sigma2=2.0, seed=SEEDS["h0"])
    y2, _ = sim.h0_record(M, N, sigma2=2.0, seed=SEEDS["h0"])
    assert np.array_equal(y1, y2)
    assert i1.noise_convention == "E|w_i|^2 = sigma^2"
    many = np.concatenate([sim.h0_record(M, 4096, sigma2=2.0, seed=SEEDS["h0"] + i)[0]
                           for i in range(8)])
    assert abs(float(np.mean(np.abs(many) ** 2)) - 2.0) < 0.1


# ======================================================================
# 5-6. the two random modes are genuinely different; adjacent states may coincide
# ======================================================================
def test_cat5_random_blocks_and_nonuniform_have_different_distributions():
    M, n = 32, 500
    stats = {}
    for mode in ("nonuniform", "random_blocks"):
        rng = np.random.default_rng(SEEDS["mode"])
        Bs, maxlens = [], []
        for _ in range(n):
            seg = sim.random_segmentation(M, mode, rng)
            assert sum(seg.lengths) == M and min(seg.lengths) >= 1
            Bs.append(seg.B)
            maxlens.append(max(seg.lengths))
        stats[mode] = (float(np.mean(Bs)), float(np.std(Bs)), Bs.count(1), Bs.count(M))
    nu_mean, nu_sd, nu_b1, nu_bM = stats["nonuniform"]
    rb_mean, rb_sd, rb_b1, rb_bM = stats["random_blocks"]
    # nonuniform: sequential 1..8 holds -> B concentrates near M/4.5, never 1 for M>8
    assert 5.0 < nu_mean < 12.0 and nu_sd < 4.0
    assert nu_b1 == 0 and nu_bM == 0
    # random_blocks: B ~ U{1..M} -> mean near (M+1)/2, and both extremes occur
    assert abs(rb_mean - (M + 1) / 2) < 2.0 and rb_sd > 6.0
    assert rb_b1 > 0 and rb_bM > 0
    assert abs(rb_mean - nu_mean) > 4.0, "the two modes must not be the same distribution"
    # and the old module's two modes were identical -- the defect being fixed
    from research.joint_w_m_optimization.stage4_detection import simulation as old
    r1 = np.random.default_rng(SEEDS["mode"])
    r2 = np.random.default_rng(SEEDS["mode"])
    same = all(tuple(old.random_segmentation(M, "nonuniform", r1).lengths)
               == tuple(old.random_segmentation(M, "random_blocks", r2).lengths)
               for _ in range(50))
    assert same, "precondition: Stage 4A's two modes really were the same algorithm"


def test_cat6_adjacent_control_segments_may_share_a_state():
    found = 0
    for s in range(60):
        _, _, tr = sim.h1_record(16, 80, snr_db=8.0, mode="uniform_short",
                                 seed=sim.seed_for("cat6", s))
        b = tr.true_block_states
        assert tr.n_observable_transitions == int(np.count_nonzero(b[1:] != b[:-1]))
        assert tr.n_observable_transitions <= tr.n_control_segments - 1
        if tr.n_observable_transitions < tr.n_control_segments - 1:
            found += 1
    assert found > 0, "the unobservable-control-event case must actually occur"


# ======================================================================
# 7. the receiver still only gets the samplewise model
# ======================================================================
def test_cat7_receiver_never_sees_the_true_segmentation(contract):
    sig = inspect.signature(glrt_detect)
    assert "seg" not in sig.parameters and "segmentation" not in sig.parameters
    assert "m_true" not in sig.parameters and "m_side" not in sig.parameters
    # Stage 5B-C added sweep_impl / sweep_counters: implementation selectors + diagnostics
    # that carry NO side information (no segmentation / no true sequence).  The security
    # intent (receiver never sees seg / m_true / m_side) is unchanged and asserted above.
    assert set(sig.parameters) <= {"y", "x", "contract", "allow_exact_sweep",
                                   "max_exact_B", "allow_exact_enumeration",
                                   "sweep_impl", "sweep_counters"}
    seg = receiver_segmentation(16)
    assert seg.B == 16 and tuple(seg.lengths) == (1,) * 16
    y, x, tr = sim.h1_record(16, 80, snr_db=8.0, mode="uniform_long", seed=SEEDS["h1"])
    assert tr.n_control_segments < 16, "precondition: the generator used fewer blocks"
    r = glrt_detect(y, x, contract=contract)
    assert r.receiver_model == "samplewise_S_is_I_M_B_equals_M"
    assert r.n_windows_scored == 80 - 16 + 1
    assert r.inner_route_policy["B"] == 16
    # the genie statistic is a separate function with a separate argument
    gsig = inspect.signature(genie_phase_aware_statistic)
    assert "m_side" in gsig.parameters


# ======================================================================
# 8-13. all five detectors: H0/H1 statistics, P_FA, P_D, independent thresholds
# ======================================================================
@pytest.fixture(scope="module")
def experiment(contract):
    """One small detection experiment shared by categories 8-13 (GLRT solved once).

    n_cal must be at least ``minimum_calibration_n(0.05, 0.05) = 59``: below that the
    tolerance bound has no valid rank and correctly refuses.  80 is used, matching the
    smoke, so the calibration is VALID and the rates are actually computed.
    """
    M, N = 8, 24
    n_cal, n_test = 80, 80
    assert n_cal >= tc.minimum_calibration_n(0.05, 0.05)
    x = lfm_reference(M, 8e-6, 10e6)
    cache = {}

    def stats_of(y, m_side):
        key = hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest()
        if key not in cache:
            cache[key] = glrt_detect(y, x, contract=contract)
        r = cache[key]
        return {"matched_filter": matched_filter_statistic(y, x),
                "energy_detector": energy_detector_statistic(y, x),
                "glrt_T": r.T, "glrt_rho": r.rho,
                "genie_phase_aware": genie_phase_aware_statistic(y, x, m_side)}, r

    cal = {d: [] for d in DETECTOR_NAMES}
    cal_seeds = [sim.seed_for("t_calib", M, N, i) for i in range(n_cal)]
    for s in cal_seeds:
        y, h0 = sim.h0_record(M, N, sigma2=1.0, seed=s)
        st, _ = stats_of(y, h0.genie_m_samplewise)
        for d in DETECTOR_NAMES:
            cal[d].append(st[d])
    test = {d: [] for d in DETECTOR_NAMES}
    test_seeds = [sim.seed_for("t_test", M, N, i) for i in range(n_test)]
    assert not (set(cal_seeds) & set(test_seeds))
    for s in test_seeds:
        y, h0 = sim.h0_record(M, N, sigma2=1.0, seed=s)
        st, _ = stats_of(y, h0.genie_m_samplewise)
        for d in DETECTOR_NAMES:
            test[d].append(st[d])
    h1 = {d: [] for d in DETECTOR_NAMES}
    h1_snr, h1_rows = [], []
    h1_seeds = []
    for mode in sim.SEGMENTATION_MODES:
        for snr in (-6.0, 8.0):
            s = sim.seed_for("t_h1", M, N, mode, snr)
            h1_seeds.append(s)
            y, xx, tr = sim.h1_record(M, N, snr_db=snr, mode=mode, seed=s)
            st, r = stats_of(y, tr.m_true_samplewise)
            for d in DETECTOR_NAMES:
                h1[d].append(st[d])
            h1_snr.append(snr)
            h1_rows.append((st, r, tr))
    assert not (set(h1_seeds) & set(cal_seeds)) and not (set(h1_seeds) & set(test_seeds))
    thr = {d: tc.calibrate_threshold(cal[d], 0.05, confidence=0.95) for d in DETECTOR_NAMES}
    ev = {d: tc.evaluate_from_statistics(test[d], h1[d], thr[d]["eta"],
                                         calibration_status=thr[d]["status"])
          for d in DETECTOR_NAMES}
    return {"M": M, "N": N, "x": x, "cal": cal, "test": test, "h1": h1,
            "h1_snr": h1_snr, "h1_rows": h1_rows, "thr": thr, "ev": ev,
            "n_cal": n_cal, "n_test": n_test,
            "cal_seeds": cal_seeds, "test_seeds": test_seeds, "h1_seeds": h1_seeds}


@pytest.mark.parametrize("detector", DETECTOR_NAMES)
def test_cat8_to_11_every_detector_has_h0_and_h1_rates(detector, experiment):
    """Categories 8, 9, 10, 11: MF, energy, GLRT-T, GLRT-rho (and genie) all get P_D."""
    ev = experiment["ev"][detector]
    thr = experiment["thr"][detector]
    n_cal, n_test = experiment["n_cal"], experiment["n_test"]
    assert thr["status"] == tc.VALID
    assert thr["eta"] is not None
    assert ev["formal_rates_withheld"] is False
    # H0 side
    assert ev["n_h0_test"] == n_test
    assert 0 <= ev["n_false_alarms"] <= n_test
    assert ev["p_fa"] == ev["n_false_alarms"] / n_test
    assert ev["p_fa_ci"]["n"] == n_test
    # H1 side -- this is what Stage 4A never computed
    assert ev["n_h1"] == 12 and ev["n_h1"] > 0
    assert 0 <= ev["n_detections"] <= 12
    assert ev["p_d"] == ev["n_detections"] / 12
    assert ev["p_miss"] == pytest.approx(1.0 - ev["p_d"])
    assert ev["n_missed"] == 12 - ev["n_detections"]
    assert ev["p_d_ci"]["n"] == 12
    # the statistic arrays really are populated for both hypotheses
    assert len(experiment["cal"][detector]) == n_cal
    assert len(experiment["test"][detector]) == n_test
    assert len(experiment["h1"][detector]) == 12
    assert all(math.isfinite(v) for v in experiment["h1"][detector])


def test_cat8b_high_snr_detection_and_pointwise_dominance(experiment):
    rows = experiment["h1_rows"]
    for st, r, tr in rows:
        assert r.certification_status in CERTIFIED
        # pointwise dominance is a theorem, not a performance claim
        assert st["glrt_T"] >= st["matched_filter"] - 1e-9 * max(1.0, st["matched_filter"])
        assert st["glrt_T"] >= st["genie_phase_aware"] - 1e-9 * max(1.0, st["genie_phase_aware"])
        assert 0.0 <= st["glrt_rho"] <= 1.0
    hi = [st for st, r, tr in rows if tr.snr_db == 8.0]
    eta = experiment["thr"]["glrt_T"]["eta"]
    assert all(s["glrt_T"] > eta for s in hi), "at +8 dB every H1 record should be detected"
    # detection performance is NOT implied by the pointwise ordering: check the actual
    # rates are computed per detector rather than inferred from statistic magnitudes
    pds = {d: experiment["ev"][d]["p_d"] for d in DETECTOR_NAMES}
    assert all(v is not None for v in pds.values())


def test_cat12_genie_h0_side_information_is_independent_and_prior_matched():
    M, N = 8, 40
    y, h0 = sim.h0_record(M, N, sigma2=1.0, seed=SEEDS["h0"])
    assert h0.genie_m_samplewise.size == M
    assert all(z in QPSK_ALPHABET for z in h0.genie_m_samplewise)
    assert h0.genie_mode in sim.SEGMENTATION_MODES
    assert sum(h0.genie_lengths) == M
    # the genie sequence comes from the state child, the noise from the noise child
    gens, _, _ = sim.spawn_streams(SEEDS["h0"])
    modes = sim.SEGMENTATION_MODES
    mode = modes[int(gens["segmentation"].integers(0, len(modes)))]
    seg = sim.random_segmentation(M, mode, gens["segmentation"])
    b = QPSK_ALPHABET[gens["state"].integers(0, 4, size=seg.B)]
    assert mode == h0.genie_mode
    assert np.array_equal(np.repeat(b, np.asarray(seg.lengths)), h0.genie_m_samplewise)
    s = math.sqrt(1.0 / 2.0)
    w = s * (gens["noise"].standard_normal(N) + 1j * gens["noise"].standard_normal(N))
    assert np.array_equal(w, y), "H0 y must be exactly the noise child's draw"
    # changing the noise seed must not change the genie sequence, and vice versa:
    # they are different children of the same root, so a different root changes both,
    # but the *provenance* above already shows they are read from different generators.
    assert h0.as_dict()["genie_independent_of_noise"].startswith("separate SeedSequence")
    assert "same as H1" in h0.as_dict()["genie_prior"]
    # the H0 genie prior matches the H1 grid's mode mixture
    counts = {}
    for i in range(240):
        _, hh = sim.h0_record(M, N, seed=sim.seed_for("prior", i))
        counts[hh.genie_mode] = counts.get(hh.genie_mode, 0) + 1
    assert set(counts) == set(sim.SEGMENTATION_MODES), "every mode must be reachable"


def test_cat13_thresholds_never_use_test_data(experiment):
    for d in DETECTOR_NAMES:
        thr = experiment["thr"][d]
        cal = np.asarray(experiment["cal"][d])
        test = np.asarray(experiment["test"][d])
        # eta must be one of the CALIBRATION values, never derived from the test sample
        assert thr["eta"] in set(cal.tolist())
        # and it must be the r-th order statistic of the calibration sample
        srt = np.sort(cal)
        assert thr["eta"] == float(srt[thr["rank"] - 1])
        assert thr["n_calibration"] == experiment["n_cal"]
        # the calibration and test samples are disjoint sets of records
        assert not (set(experiment["cal_seeds"]) & set(experiment["test_seeds"]))
    # the three seed families are mutually disjoint
    assert not (set(experiment["cal_seeds"]) & set(experiment["test_seeds"]))
    assert not (set(experiment["cal_seeds"]) & set(experiment["h1_seeds"]))
    assert not (set(experiment["test_seeds"]) & set(experiment["h1_seeds"]))


# ======================================================================
# 14-17. tolerance rank, insufficient calibration, ties, confidence intervals
# ======================================================================
def test_cat14_binom_sf_matches_exact_rational_and_rank_matches_brute_force():
    worst = 0.0
    for n in (1, 2, 5, 10, 20, 40):
        for p in (Fraction(1, 20), Fraction(1, 2), Fraction(1, 1000)):
            q = 1 - p
            for r in range(0, n + 2):
                ex = float(tc.binom_sf_exact(r, n, q))
                fl = tc.binom_sf(r, n, float(q))
                if ex > 1e-250:
                    worst = max(worst, abs(fl - ex) / ex)
                else:
                    worst = max(worst, abs(fl - ex))
    assert worst < 1e-9, f"binom_sf deviates from exact by {worst}"
    # rank selection vs exact brute force
    for n in range(1, 41):
        for p in (Fraction(1, 20), Fraction(1, 10), Fraction(1, 2)):
            alpha = Fraction(1, 20)
            q = 1 - p
            r_exact = next((r for r in range(1, n + 1)
                            if tc.binom_sf_exact(r, n, q) <= alpha), None)
            r_float = tc.choose_tolerance_rank(n, float(p), float(alpha))
            assert r_exact == r_float, f"n={n} p={p}: exact={r_exact} float={r_float}"


def test_cat14b_rank_is_the_smallest_valid_and_gives_the_stated_guarantee():
    n, p, alpha = 80, 0.05, 0.05
    r = tc.choose_tolerance_rank(n, p, alpha)
    assert r == 80, "at n=80, p=0.05 the conservative rank is the sample maximum"
    q = 1 - p
    assert tc.binom_sf(r, n, q) <= alpha
    assert tc.binom_sf(r - 1, n, q) > alpha, "r must be the SMALLEST valid rank"
    assert tc.binom_sf(r, n, q) == pytest.approx(0.95 ** 80, rel=1e-12)
    # Monte Carlo verification of the coverage claim (distribution-free)
    rng = np.random.default_rng(SEEDS["calib"])
    hits = 0
    trials = 600
    for _ in range(trials):
        cal = rng.exponential(1.0, size=n)
        eta = float(np.sort(cal)[r - 1])
        hits += (math.exp(-eta) <= p)      # exact true P_FA for Exp(1)
    assert hits / trials >= 1 - alpha - 0.02, (
        f"coverage {hits/trials} should be at least ~{1-alpha}")


def test_cat15_insufficient_calibration_refuses_and_withholds_rates():
    vals = [float(i) for i in range(80)]
    cal = tc.calibrate_threshold(vals, 0.001, confidence=0.95)
    assert cal["status"] == tc.INSUFFICIENT_CALIBRATION
    assert cal["eta"] is None and cal["rank"] is None
    assert cal["minimum_n_required"] == 2995
    assert cal["may_report_formal_pd_under_this_target"] is False
    assert "No threshold is returned" in cal["reason"]
    ev = tc.evaluate_from_statistics(vals, [1.0, 2.0], cal["eta"],
                                     calibration_status=cal["status"])
    assert ev["formal_rates_withheld"] is True
    assert ev["p_fa"] is None and ev["p_d"] is None and ev["p_miss"] is None
    assert ev["p_fa_ci"] is None and ev["p_d_ci"] is None
    # n=80 at p=0.05 IS sufficient, and degenerates to the maximum -- not relaxed
    ok = tc.calibrate_threshold(vals, 0.05, confidence=0.95)
    assert ok["status"] == tc.VALID
    assert ok["rank"] == 80 and ok["eta"] == max(vals)
    assert ok["rank_is_sample_max"] is True
    assert ok["achieved_confidence"] >= 0.95
    # p=0.01 at n=80 is already insufficient
    assert tc.calibrate_threshold(vals, 0.01)["status"] == tc.INSUFFICIENT_CALIBRATION
    assert tc.minimum_calibration_n(0.05, 0.05) == 59
    assert tc.minimum_calibration_n(0.001, 0.05) == 2995


def test_cat16_ties_use_the_strict_greater_rule_and_stay_conservative():
    # To exercise ties the rank must be strictly below n, so that eta is a duplicated
    # value with calibration points above it in rank but not in value.  n=200 at p=0.05
    # gives r ~ 195 > 100, so with 100 copies of 1.0 and 100 of 2.0, eta = 2.0 and the
    # strict '>' count (0) is below n-r.
    vals = [1.0] * 100 + [2.0] * 100
    cal = tc.calibrate_threshold(vals, 0.05, confidence=0.95)
    assert cal["status"] == tc.VALID
    assert cal["rank"] > 100 and cal["rank"] < 200
    eta = cal["eta"]
    assert eta == 2.0
    n_exceed = sum(v > eta for v in vals)
    assert n_exceed == cal["n_exceeding_in_calibration"] == 0
    assert cal["n_minus_rank"] > 0
    assert n_exceed < cal["n_minus_rank"], "strict '>' must not exceed the rank count"
    assert cal["ties_present"] is True
    assert cal["decision_rule"].startswith("z > eta")
    # a test value exactly equal to eta must NOT be a false alarm
    ev = tc.evaluate_from_statistics([eta, eta, eta + 1e-9], [eta], eta)
    assert ev["n_false_alarms"] == 1
    assert ev["n_detections"] == 0
    # known-variance decision at exact equality is H0 (strict rule)
    d = known_variance_decision(Fraction(eta), 1.0, eta)
    assert d["decision"] == DECISION_H0 and d["exact_equality_with_threshold"] is True
    # at rank == n there are no exceedances and no tie discrepancy -- also correct
    top = tc.calibrate_threshold([float(i) for i in range(80)], 0.05)
    assert top["rank"] == 80 and top["n_exceeding_in_calibration"] == 0
    assert top["ties_present"] is False


def test_cat17_confidence_interval_boundaries_are_exact():
    for n in (1, 10, 30, 80, 3000):
        ci = tc.binomial_ci(0, n, 0.95)
        assert ci["exact_one_sided_lower"] == 0.0
        assert ci["exact_one_sided_upper"] == pytest.approx(1 - 0.05 ** (1 / n), rel=1e-12)
        assert ci["exact_two_sided_upper"] == pytest.approx(1 - 0.025 ** (1 / n), rel=1e-12)
        assert ci["wilson_lo"] == 0.0
        assert ci["zero_alarm_upper_one_sided"] == ci["exact_one_sided_upper"]
        full = tc.binomial_ci(n, n, 0.95)
        assert full["exact_one_sided_upper"] == 1.0
        assert full["exact_two_sided_lower"] == pytest.approx((0.05 / 2) ** (1 / n), rel=1e-12)
        assert full["wilson_hi"] == 1.0
    # one-sided vs two-sided must not be confused
    assert tc.binomial_ci(0, 80)["exact_one_sided_upper"] < tc.binomial_ci(0, 80)["exact_two_sided_upper"]
    assert tc.binomial_ci(0, 30)["exact_one_sided_upper"] == pytest.approx(0.095034, abs=1e-5)
    assert tc.binomial_ci(0, 80)["exact_one_sided_upper"] == pytest.approx(0.036754, abs=1e-5)
    assert tc.binomial_ci(0, 3000)["exact_one_sided_upper"] == pytest.approx(0.000998, abs=1e-6)
    # a mid-range k must bracket the empirical rate
    ci = tc.binomial_ci(5, 80)
    assert ci["exact_two_sided_lower"] < 5 / 80 < ci["exact_two_sided_upper"]
    assert ci["wilson_lo"] < 5 / 80 < ci["wilson_hi"]
    # Bonferroni: per-cell 95% is not family-wise 95%
    assert tc.bonferroni_alpha(0.05, 30) == pytest.approx(0.05 / 30)
    fw = tc.calibrate_threshold([float(i) for i in range(80)], 0.05,
                                confidence=1 - tc.bonferroni_alpha(0.05, 30))
    assert fw["status"] in (tc.VALID, tc.INSUFFICIENT_CALIBRATION)


# ======================================================================
# 18. rho overflow and extreme values; dtype gate
# ======================================================================
@pytest.mark.parametrize("name,t,lo,hi", [
    ("normal", Fraction(3), 1.0, 10.0),
    ("y_hi_inf", Fraction(3), 1.0, math.inf),
    ("y_lo_zero", Fraction(3), 0.0, 10.0),
    ("both_inf", Fraction(3), math.inf, math.inf),
    ("y_all_zero", Fraction(0), 0.0, 0.0),
    ("T_zero", Fraction(0), 1.0, 10.0),
    ("T_zero_inf_hi", Fraction(0), 0.0, math.inf),
    ("huge_finite", Fraction(10) ** 300, 1e300, 1e308),
    ("huge_T", Fraction(10) ** 308, 1e308, math.inf),
    ("tiny", Fraction(1, 2) ** 1074, 5e-324, 1e-323),
    ("zero_residual", Fraction(10), 10.0, 10.0),
    ("dbl_max_norm", Fraction(10) ** 300, 1.7976931348623157e308, math.inf),
])
def test_cat18_rho_interval_is_total_ordered_and_nan_free(name, t, lo, hi):
    r = rho_interval(t, lo, hi)
    assert 0.0 <= r["rho_lo"] <= r["rho_hi"] <= 1.0, name
    for v in (r["rho_lo"], r["rho_hi"], r["rho"]):
        assert not math.isnan(v), name
    assert isinstance(r["certifiable"], bool)
    if name == "y_all_zero":
        assert r["y_is_zero"] and r["rho"] == 0.0
    if name == "y_hi_inf":
        assert r["rho_lo"] == 0.0 and r["norm_upper_infinite"]
    if name == "both_inf":
        assert (r["rho_lo"], r["rho_hi"]) == (0.0, 1.0)
    if name == "zero_residual":
        assert r["zero_residual_possible"] and r["rho_hi"] == 1.0


def test_cat18b_rho_rejects_nan_and_invalid_intervals_and_inconsistency():
    with pytest.raises(ValueError):
        rho_interval(Fraction(1), math.nan, 1.0)
    with pytest.raises(ValueError):
        rho_interval(Fraction(1), 0.0, math.nan)
    with pytest.raises(ValueError):
        rho_interval(Fraction(-1), 1.0, 2.0)
    with pytest.raises(ValueError):
        rho_interval(Fraction(1), -1.0, 2.0)
    with pytest.raises(ValueError):
        rho_interval(Fraction(1), 5.0, 2.0)
    bad = rho_interval(Fraction(11), 1.0, 10.0)     # T > norm upper contradicts the theorem
    assert bad["certifiable"] is False
    assert "inconsistent_T_exceeds_certified_norm_upper_bound" in bad["flags"]
    d = unknown_variance_decision(bad["rho_lo"], bad["rho_hi"], 0.5, CERTIFIED_UNIQUE,
                                  rho_certifiable=False)
    assert d["decision"] == DECISION_UNRESOLVED


def test_cat18c_stage4a_rho_would_have_crashed_on_an_infinite_norm_bound():
    """Documents the defect being fixed: Fraction(inf) raises."""
    from research.joint_w_m_optimization.stage4_detection.glrt import rho_interval as old_rho
    with pytest.raises((OverflowError, ValueError)):
        old_rho(Fraction(3), 1.0, math.inf)
    new = rho_interval(Fraction(3), 1.0, math.inf)
    assert 0.0 <= new["rho_lo"] <= new["rho_hi"] <= 1.0


def test_cat18d_extreme_but_finite_records_do_not_crash_the_detector(contract):
    M = 8
    x = lfm_reference(M, 8e-6, 10e6)
    for scale in (1e-150, 1e150):
        y, _, _ = sim.h1_record(M, 40, snr_db=6.0, mode="samplewise", seed=SEEDS["h1"])
        ys = y * scale
        xs = x * scale
        r = glrt_detect(ys, xs, contract=contract)
        assert math.isfinite(r.T) or r.T_exact
        assert 0.0 <= r.rho_lo <= r.rho_hi <= 1.0
        assert not math.isnan(r.rho)
    # a zero record is still handled
    r0 = glrt_detect(np.zeros(40, dtype=np.complex128), x, contract=contract)
    assert Fraction(r0.T_exact) == 0 and r0.rho == 0.0
    assert "y_is_zero_rho_undefined_set_to_zero" in r0.degenerate_flags


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_cat18e_exact_embeddable_dtypes_are_accepted_and_recorded(contract, dtype):
    """The claim is that WIDENING to binary64 is exact, not that narrowing was lossless.

    complex128 -> complex64 discards mantissa bits, so the statistic of a narrowed record
    legitimately differs from the original.  The reference must therefore be the same
    narrowed values widened back, which isolates the widening step that the gate promises
    is exact.  An earlier draft compared against the original complex128 record and so
    tested the lossy narrowing instead.
    """
    M = 8
    x = lfm_reference(M, 8e-6, 10e6)
    y, _, _ = sim.h1_record(M, 40, snr_db=8.0, mode="samplewise", seed=SEEDS["h1"])
    src = y.real if np.dtype(dtype).kind == "f" else y
    yy = src.astype(dtype)
    r = glrt_detect(yy, x, contract=contract)
    assert r.input_dtypes["y"]["input_dtype"] == str(np.dtype(dtype))
    assert r.input_dtypes["y"]["exact"] is True
    assert r.certification_status in CERTIFIED
    reference = glrt_detect(yy.astype(np.complex128), x, contract=contract)
    assert r.T_exact == reference.T_exact, "widening to binary64 must be exact"
    assert r.k_hat == reference.k_hat


@pytest.mark.parametrize("bad", ["object", "int_huge", "uint_huge", "str", "nan", "inf"])
def test_cat18f_unsupported_inputs_are_refused_not_silently_coerced(contract, bad):
    M = 8
    x = lfm_reference(M, 8e-6, 10e6)
    y, _, _ = sim.h1_record(M, 40, snr_db=8.0, mode="samplewise", seed=SEEDS["h1"])
    if bad == "object":
        yy = np.array([complex(v) for v in y], dtype=object)
    elif bad == "int_huge":
        yy = np.full(40, 2 ** 60, dtype=np.int64)
    elif bad == "uint_huge":
        yy = np.full(40, 2 ** 63 + 5, dtype=np.uint64)
    elif bad == "str":
        yy = np.array(["a"] * 40)
    elif bad == "nan":
        yy = np.full(40, np.nan)
    else:
        yy = np.full(40, np.inf)
    with pytest.raises((UnsupportedInputDtype, ValueError)):
        glrt_detect(yy, x, contract=contract)
    # in-range integers and bool ARE exact, so they are accepted
    r = glrt_detect(np.arange(40, dtype=np.int64), x, contract=contract)
    assert r.input_dtypes["y"]["input_dtype"] == "int64"
    r2 = glrt_detect(np.ones(40, dtype=bool), x, contract=contract)
    assert r2.input_dtypes["y"]["input_dtype"] == "bool"


def test_cat18g_dtype_is_validated_before_any_conversion():
    """The original dtype must be inspected, not the post-conversion one."""
    arr = np.array([1.5, 2.5], dtype=np.float32)
    got, info = validate_input_dtype(arr, "y")
    assert got.dtype == np.dtype(np.float32), "must return the ORIGINAL dtype"
    assert info["input_dtype"] == "float32"
    assert info["exact"] is True
    huge = np.array([2 ** 60], dtype=np.int64)
    with pytest.raises(UnsupportedInputDtype):
        validate_input_dtype(huge, "y")
    if np.dtype(np.longdouble) != np.dtype(np.float64):
        with pytest.raises(UnsupportedInputDtype):
            validate_input_dtype(np.array([1.0], dtype=np.longdouble), "y")


# ======================================================================
# 19-20. R1.4.1 gates integration, and the original GLRT mathematics regression
# ======================================================================
def test_cat19_r141_gates_are_live_inside_the_detection_path(contract):
    assert contract.certifiable
    assert contract.subtract_divide["n_failed"] == 0
    assert contract.subtract_divide["n_discriminated_wrong_modes"] == 4
    assert contract.fraction_ties["n_wrong_direction"] == 0
    assert contract.fraction_ties["n_cases_that_discriminate_ties_to_away"] > 0
    assert contract.platform_gate["all_supported"] is True
    M = 8
    x = lfm_reference(M, 8e-6, 10e6)
    y, _, _ = sim.h1_record(M, 40, snr_db=6.0, mode="samplewise", seed=SEEDS["h1"])
    r = glrt_detect(y, x, contract=contract)
    assert r.environment_certifiable is True
    # a failed contract must refuse, not fall back
    bad = run_environment_contract(strict=False)
    bad.certifiable = False
    bad.failures = ("platform_gate: simulated",)
    with pytest.raises(EnvironmentError):
        glrt_detect(y, x, contract=bad)
    with pytest.raises(EnvironmentError):
        assert_certifiable(bad)


@pytest.mark.parametrize("M", [1, 2, 3, 4])
def test_cat20_full_enumeration_matches_glrt(M, contract):
    N = M + 5
    x = lfm_reference(M, 8e-6, 10e6)
    for snr in (-4.0, 8.0):
        y, _, _ = sim.h1_record(M, N, snr_db=snr, mode="samplewise",
                                seed=sim.seed_for("cat20", M, snr))
        t_ex, k_ex, m_ex = _enum_glrt(y, x)
        r = glrt_detect(y, x, contract=contract)
        assert Fraction(r.T_exact) == t_ex, f"M={M} snr={snr}"
        assert r.k_hat == k_ex
        a, _ = gauge_align(r.symbols_raw)
        b, _ = gauge_align(m_ex)
        assert np.array_equal(a, b)


def test_cat20b_both_glrt_forms_match_the_profile_likelihood(contract):
    M, N = 8, 48
    x = lfm_reference(M, 8e-6, 10e6)
    y, _, _ = sim.h1_record(M, N, snr_db=6.0, mode="nonuniform", seed=SEEDS["h1"])
    r = glrt_detect(y, x, contract=contract)
    seg = receiver_segmentation(M)
    e_x = exact_e_x(x)
    best = Fraction(-1)
    for k in range(num_legal_windows(N, M)):
        c = exact_correlation_row(y, x, seg, k)
        j, _, _, _ = exact_complex_window_optimum_sweep(c, e_x)
        best = max(best, j)
    assert Fraction(r.T_exact) == best
    norm2 = _exact_norm2(y)
    t = Fraction(r.T_exact)
    assert r.rho_lo <= float(t / norm2) <= r.rho_hi
    lam = (norm2 / (norm2 - t)) ** N
    eta_rho = 0.5
    eta_lambda = (1.0 / (1.0 - eta_rho)) ** N
    assert (float(t / norm2) > eta_rho) == (float(lam) > eta_lambda)
    d = known_variance_decision(best, 1.0, float(best) * 0.5)
    assert d["decision"] == DECISION_H1
    assert d["log_lambda"] == pytest.approx(float(best), rel=1e-12)


def test_cat20c_gauge_invariance_and_bounds(contract):
    M, N = 8, 40
    x = lfm_reference(M, 8e-6, 10e6)
    y, _, tr = sim.h1_record(M, N, snr_db=10.0, mode="nonuniform", seed=SEEDS["gauge"])
    base = glrt_detect(y, x, contract=contract)
    aligned, _ = gauge_align(base.symbols_raw)
    ser_base = float(np.mean(aligned != gauge_align(tr.m_true_samplewise)[0]))
    for q in QPSK_ALPHABET:
        m_rot = q * tr.m_true_samplewise
        assert np.array_equal(gauge_align(m_rot)[0], aligned)
        assert float(np.mean(aligned != gauge_align(m_rot)[0])) == ser_base
        r = glrt_detect(y, x, contract=contract)
        assert r.T_exact == base.T_exact
    for mode in sim.SEGMENTATION_MODES:
        for snr in (-8.0, 12.0):
            yy, xx, _ = sim.h1_record(M, N, snr_db=snr, mode=mode,
                                      seed=sim.seed_for("bounds", mode, snr))
            rr = glrt_detect(yy, xx, contract=contract)
            assert Fraction(0) <= Fraction(rr.T_exact) <= _exact_norm2(yy)
            assert 0.0 <= rr.rho_lo <= rr.rho_hi <= 1.0


def test_cat20d_b1_equals_full_window_exact_glrt(contract):
    for mode in ("nonuniform", "samplewise", "random_blocks"):
        M, N = 12, 60
        y, x, _ = sim.h1_record(M, N, snr_db=2.0, mode=mode,
                                seed=sim.seed_for("cat20d", mode))
        r = glrt_detect(y, x, contract=contract)
        fw = full_window_exact_glrt(y, x)
        assert Fraction(r.T_exact) == fw["T_exact"]
        assert r.k_hat == fw["k_hat"]
        assert fw["n_windows_solved"] == num_legal_windows(N, M)
        assert r.n_windows_exact_solved <= fw["n_windows_solved"]
        assert r.n_windows_exact_solved + r.n_windows_valid_pruned == r.n_windows_scored


def test_cat20e_unresolved_is_never_a_certified_decision(contract):
    M, N = 16, 80
    x = lfm_reference(M, 8e-6, 10e6)
    y, _, _ = sim.h1_record(M, N, snr_db=0.0, mode="samplewise", seed=SEEDS["weak"])
    r = glrt_detect(y, x, contract=contract, allow_exact_sweep=False,
                    allow_exact_enumeration=False)
    assert r.certification_status == UNRESOLVED and r.safety_level == "not_certified"
    assert "search_UNRESOLVED" in r.degenerate_flags
    r.decide(sigma2=1.0, eta=0.0, eta_rho=0.5)
    assert r.known_variance["decision"] == DECISION_UNRESOLVED
    assert r.unknown_variance["decision"] == DECISION_UNRESOLVED
    assert unknown_variance_decision(0.4, 0.6, 0.5, CERTIFIED_UNIQUE)["decision"] == DECISION_UNRESOLVED
    assert unknown_variance_decision(0.6, 0.7, 0.5, CERTIFIED_UNIQUE)["decision"] == DECISION_H1
    assert unknown_variance_decision(0.2, 0.4, 0.5, CERTIFIED_UNIQUE)["decision"] == DECISION_H0


def test_no_tautologies_and_no_hash_seeds():
    tree = ast.parse(inspect.getsource(sys.modules[__name__]))
    hashes = [n.lineno for n in ast.walk(tree)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
              and n.func.id == "hash"]
    assert not hashes, f"hash-derived seed at {hashes}"

    def taut(node):
        if isinstance(node, ast.Constant) and node.value is True:
            return True
        if isinstance(node, ast.BoolOp):
            return any(isinstance(v, ast.Constant) and v.value is True for v in node.values)
        if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name):
            return any(isinstance(c, ast.Name) and c.id == node.left.id
                       for c in node.comparators)
        return False

    bad = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert) and taut(n.test)]
    assert not bad, f"tautological assertion at {bad}"
    assert all(isinstance(v, int) for v in SEEDS.values())
    assert len(set(SEEDS.values())) == len(SEEDS)