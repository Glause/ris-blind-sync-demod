import numpy as np
from scipy.signal import resample_poly

from ris_blind_sync.measurements import wideband


def test_receive_diagnostics_follow_refined_winner(monkeypatch):
    rng = np.random.default_rng(0)
    y = rng.normal(size=127) + 1j * rng.normal(size=127)
    reference = np.exp(1j * np.arange(17)**2 / 11)
    decimation = 3
    refined_states = np.array([0, 0, 1, 1, 1, 3], dtype=np.int8)

    def initial_fit(windows):
        return np.zeros(windows.shape, dtype=np.int8), np.ones(len(windows))

    def neighbor_fit(windows, seeds, rounds):
        np.testing.assert_array_equal(seeds, np.zeros_like(seeds))
        return np.tile(refined_states, (len(windows), 1)), np.arange(len(windows))

    monkeypatch.setattr(wideband, "fit_candidates", initial_fit)
    monkeypatch.setattr(wideband, "mm_bcd", neighbor_fit)

    rows, before, curves, estimates = wideband.receive(y, reference, [1], decimation)
    estimate = estimates[1]
    lag = rows[0]["estimated_lag"]
    assert estimate["estimated_lag"] == lag
    expanded = np.repeat(refined_states, decimation)[:len(reference)]
    np.testing.assert_array_equal(estimate["decimated_states"], refined_states)
    np.testing.assert_array_equal(estimate["expanded_states"], expanded)
    assert estimate["transition_count"] == 2
    np.testing.assert_array_equal(estimate["dwell_lengths_decimated"], [2, 3, 1])
    np.testing.assert_array_equal(estimate["dwell_lengths_expanded"], [6, 9, 2])
    np.testing.assert_allclose(estimate["expanded_occupancy_ratio"], [6/17, 9/17, 0, 2/17])

    window = slice(lag, lag + len(reference))
    z = resample_poly(y[window] * reference.conj(), 1, decimation)
    np.testing.assert_allclose(estimate["estimated_gain"], np.vdot(wideband.Q[refined_states], z) / len(z))
    cleaned = y.copy()
    cleaned[window] *= wideband.Q[expanded].conj()
    np.testing.assert_array_equal(before, wideband.pulse_compress(y, reference))
    np.testing.assert_array_equal(curves[1], wideband.pulse_compress(cleaned, reference))
