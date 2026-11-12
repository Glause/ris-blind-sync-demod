import numpy as np
from ris_blind_sync.evaluation.metrics import paired_bootstrap_difference

def test_paired_bootstrap_reports_zero_for_identical_methods():
    values = np.array([10.0, 20.0, 30.0, 40.0])
    result = paired_bootstrap_difference(values, values, n_boot=200, seed=7)
    assert result["mean_difference"] == 0.0
    assert result["ci95"] == [0.0, 0.0]
    assert result["n"] == 4

from ris_blind_sync.evaluation.metrics import summarize_records


def test_conditional_accuracy_uses_paired_ratio_replicates():
    rows = [
        dict(seed=1, k_true=0, k_math=0, k_cnn=1, acc_math=80., acc_cnn=40.),
        dict(seed=2, k_true=0, k_math=1, k_cnn=0, acc_math=30., acc_cnn=90.),
    ]
    report = summarize_records(rows, n_boot=100, seed=7)
    assert report["math"]["conditional_accuracy_percent"] == 80.
    assert report["cnn"]["conditional_accuracy_percent"] == 90.
    assert report["paired_difference"]["conditional_accuracy_percent"]["mean_difference"] == 10.
    assert report["paired_difference"]["conditional_accuracy_percent"]["defined_replicates"] < 100


def test_pooled_bootstrap_preserves_cross_snr_seed_clusters():
    rows = [dict(seed=seed, snr=snr, k_true=0, k_math=0, k_cnn=0,
                 acc_math=10., acc_cnn=10. + gain)
            for seed, gain in ((1, 5.), (2, -5.)) for snr in (-4, 0, 6)]
    report = summarize_records(rows, n_boot=1000)
    delta = report["paired_difference"]["modulation_accuracy_percent"]
    assert report["n_records"] == 6 and report["n_independent_seeds"] == 2
    assert delta["mean_difference"] == 0.
    assert delta["ci95"] == [-5., 5.]
