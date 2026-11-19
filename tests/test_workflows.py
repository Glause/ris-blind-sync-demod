"""Integration regressions for the previously unexecuted training/evaluation paths."""
import numpy as np
import torch

from ris_blind_sync.learning.cnn import CNN1D, OFFSET_RADIUS
from ris_blind_sync.learning.features import build_iq_context
from ris_blind_sync.learning.inference import correct_window, load_correction_model
from ris_blind_sync.learning.train import build_groups, split_record_indices, train
from ris_blind_sync.config import SimulationConfig
from ris_blind_sync.simulation import generate_synthetic_case
from ris_blind_sync.experiments.evaluate import run


def test_group_split_and_shared_features():
    groups, metadata = build_groups(n_per_snr=1, snrs=(-4., 0.), return_metadata=True)
    train_ids, val_ids = split_record_indices(len(groups))
    assert set(train_ids).isdisjoint(val_ids)
    assert len(train_ids) + len(val_ids) == len(groups)
    for group, row in zip(groups, metadata):
        case = generate_synthetic_case(SimulationConfig(snr_db=row["snr"], seed=row["seed"]))
        for (feature, label), center in zip(group, row["centers"]):
            np.testing.assert_array_equal(feature, build_iq_context(case["y"], case["x"], center))
            assert label == np.clip(row["k_true"] - center, -8, 8) + OFFSET_RADIUS


def test_training_checkpoint_roundtrip(tmp_path):
    # Exercise a complete epoch and the actual checkpoint reader on original-record splits.
    torch.set_num_threads(1)
    path = tmp_path / "trained.pth"
    report = train(path, epochs=1, n_per_snr=1, snrs=(-4., 0.))
    model, device = load_correction_model(path, device="cpu")
    case = generate_synthetic_case(SimulationConfig())
    corrected, delta = correct_window(model, device, case["y"], case["x"], 0)
    assert 0 <= corrected <= len(case["y"]) - len(case["x"])
    assert -8 <= delta <= 8
    assert report["train_records"] == report["validation_records"] == 1
    resumed = train(path, epochs=1, n_per_snr=1, snrs=(-4., 0.), device="cpu",
                    dataset=tmp_path / "trained_training/dataset.npz")
    assert report["history"] == resumed["history"]
    assert report["dataset_sha256"] == resumed["dataset_sha256"]


def test_full_evaluation_noop_correction(tmp_path):
    torch.set_num_threads(1)
    model = CNN1D()
    for parameter in model.parameters():
        parameter.data.zero_()
    model.fc[-1].bias.data[OFFSET_RADIUS] = 1
    checkpoint = tmp_path / "noop.pth"
    torch.save(model.state_dict(), checkpoint)
    output = tmp_path / "evaluation.json"
    report = run(samples=1, checkpoint=checkpoint, output=output)
    assert len(report["records"]) == 6
    for row in report["records"]:
        assert row["k_cnn"] == row["k_math"]
        assert row["acc_cnn"] == row["acc_math"]
    assert report["pooled"]["paired_difference"]["modulation_accuracy_percent"]["ci95"] == [0., 0.]
    assert report["pooled"]["n_independent_seeds"] == 1
    with np.load(output.with_suffix(".signals.npz")) as data:
        assert data["y"].shape == (6, 3200)
