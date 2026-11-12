import numpy as np
from ris_blind_sync.evaluation.metrics import paired_bootstrap_difference

def test_paired_bootstrap_reports_zero_for_identical_methods():
    values = np.array([10.0, 20.0, 30.0, 40.0])
    result = paired_bootstrap_difference(values, values, n_boot=200, seed=7)
    assert result["mean_difference"] == 0.0
    assert result["ci95"] == [0.0, 0.0]
    assert result["n"] == 4
