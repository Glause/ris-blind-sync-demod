"""Mixture-centre training with a split of original records and an audit trail."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..config import SimulationConfig
from ..provenance import environment, sha256
from ..simulation import generate_synthetic_case
from ..solver.core import build_sliding_matrix, stci_coarse, expp_1d, m_sign_init
from ..solver.candidate_search import A2_FINAL_PRESET, solve_joint
from .cnn import CNN1D, OFFSET_RADIUS
from .features import build_iq_context

TRAIN_SNRS = (-4., -2., 0., 2.)
TRAIN_SEED_START = 20000


def build_groups(n_per_snr=600, snrs=TRAIN_SNRS, seed_start=TRAIN_SEED_START,
                 return_metadata=False):
    groups, metadata, seed = [], [], seed_start
    for snr in snrs:
        for index in range(n_per_snr):
            case = generate_synthetic_case(SimulationConfig(snr_db=float(snr), seed=seed))
            y, x = case["y"], case["x"]
            k_true = case["n_delay_true_1based"] - 1
            windows = build_sliding_matrix(y, len(x))
            coarse = stci_coarse(windows, x)
            initial = m_sign_init(windows[:, coarse], x)
            _, raw = expp_1d(windows, x, initial, coarse,
                             max(1, int(len(x) * .5)), iterations=30)
            mathematical = solve_joint(y, x, **A2_FINAL_PRESET)["k_est"]
            centers = [int(raw), int(mathematical)]
            residuals = [int(k_true - center) for center in centers]
            groups.append([(build_iq_context(y, x, center),
                            int(np.clip(residual, -OFFSET_RADIUS, OFFSET_RADIUS)) + OFFSET_RADIUS)
                           for center, residual in zip(centers, residuals)])
            metadata.append({"record_id": len(metadata), "seed": seed, "snr": snr,
                             "k_true": int(k_true), "centers": centers,
                             "unclipped_residuals": residuals})
            seed += 1
            if (index + 1) % 100 == 0:
                print(f"training_records snr={snr:g} completed={index+1}/{n_per_snr}", flush=True)
    return (groups, metadata) if return_metadata else groups


def split_record_indices(n_records, seed=0):
    if n_records < 2:
        raise ValueError("At least two original records are required.")
    order = torch.randperm(n_records, generator=torch.Generator().manual_seed(seed)).numpy()
    split = min(n_records - 1, max(1, int(.85 * n_records)))
    return order[:split], order[split:]


def train(output, epochs=15, seed=0, *, n_per_snr=600, snrs=TRAIN_SNRS,
          dataset=None, device=None):
    if epochs < 1 or n_per_snr < 1:
        raise ValueError("epochs and n_per_snr must be positive")
    started = time.monotonic()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    audit_dir = output.parent / (output.stem + "_training")
    audit_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    provenance = environment()
    if dataset:
        dataset = Path(dataset)
        metadata = json.loads((dataset.parent / "records.json").read_text())
        with np.load(dataset) as cache:
            features, labels = cache["features"], cache["labels"]
            train_ids, val_ids = split_record_indices(len(metadata), seed)
            np.testing.assert_array_equal(train_ids, cache["train_record_ids"])
            np.testing.assert_array_equal(val_ids, cache["validation_record_ids"])
        if len(metadata) != n_per_snr * len(snrs) or features.shape != (len(metadata), 2, 2, 321):
            raise ValueError("Cached dataset does not match the fixed training protocol.")
        for index, row in enumerate(metadata):
            if row["seed"] != TRAIN_SEED_START + index or row["snr"] != snrs[index // n_per_snr]:
                raise ValueError("Cached record identities do not match training protocol.")
        if dataset.resolve() != (audit_dir / "dataset.npz").resolve():
            raise ValueError("Resume from the dataset in the checkpoint's own audit directory.")
        print(f"reusing_dataset={dataset} sha256={sha256(dataset)}", flush=True)
    else:
        groups, metadata = build_groups(n_per_snr, snrs, return_metadata=True)
        train_ids, val_ids = split_record_indices(len(groups), seed)
        # Expand only after selecting disjoint original-record partitions.
        features = np.stack([[view[0] for view in group] for group in groups])
        labels = np.asarray([[view[1] for view in group] for group in groups], dtype=np.int64)
        np.savez_compressed(audit_dir / "dataset.npz", features=features, labels=labels,
                            train_record_ids=train_ids, validation_record_ids=val_ids)
    train_members = set(train_ids.tolist())
    for row in metadata:
        row["partition"] = "train" if row["record_id"] in train_members else "validation"
    (audit_dir / "records.json").write_text(json.dumps(metadata, indent=2) + "\n")

    def expand(ids):
        return TensorDataset(torch.from_numpy(features[ids].reshape(-1, 2, 321)),
                             torch.from_numpy(labels[ids].reshape(-1)))
    train_set, val_set = expand(train_ids), expand(val_ids)
    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=256)
    model = CNN1D().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    best, best_state, history, best_epoch = -1., None, [], None
    for epoch in range(epochs):
        model.train()
        total = 0.
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        model.eval()
        predictions = []
        with torch.inference_mode():
            for x, _ in val_loader:
                predictions.append(model(x.to(device)).argmax(1).cpu().numpy())
        prediction = np.concatenate(predictions).reshape(len(val_ids), 2)
        truth = labels[val_ids]
        accuracy = float(np.mean(prediction == truth))
        epoch_row = {"epoch": epoch + 1, "training_loss": total / len(train_set),
                     "validation_accuracy": accuracy,
                     "validation_offset_mae": float(np.mean(np.abs(prediction - truth))),
                     "validation_math_center_accuracy": float(np.mean(prediction[:, 1] == truth[:, 1])),
                     "validation_raw_center_accuracy": float(np.mean(prediction[:, 0] == truth[:, 0]))}
        history.append(epoch_row)
        with (audit_dir / "epochs.jsonl").open("a" if epoch else "w") as log:
            log.write(json.dumps(epoch_row) + "\n")
        print(json.dumps(epoch_row), flush=True)
        if accuracy > best:
            best, best_epoch = accuracy, epoch + 1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            np.savez_compressed(audit_dir / "best_validation_predictions.npz",
                                record_ids=val_ids, prediction=prediction, label=truth)
    torch.save(best_state, output)
    report = {"provenance": provenance, "device": str(device),
              "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
              "seed": seed, "epochs": epochs, "best_epoch": best_epoch,
              "best_validation_accuracy": best, "selection_rule": "first maximum validation view accuracy",
              "train_records": len(train_ids), "validation_records": len(val_ids),
              "train_views": len(train_set), "validation_views": len(val_set),
              "snrs": list(snrs), "records_per_snr": n_per_snr,
              "seed_start": TRAIN_SEED_START, "seed_end": TRAIN_SEED_START + len(metadata) - 1,
              "simulation_config": asdict(SimulationConfig()), "solver_preset": A2_FINAL_PRESET,
              "raw_expp_iterations": 30, "feature_shape": [2, 321],
              "feature_normalization": "joint IQ mean and population standard deviation; epsilon=1e-12",
              "optimizer": {"name": "Adam", "learning_rate": 1e-3, "batch_size": 64},
              "deterministic_algorithms": True, "checkpoint_sha256": sha256(output),
              "dataset_sha256": sha256(audit_dir / "dataset.npz"),
              "clipped_training_views": sum(abs(d) > OFFSET_RADIUS for row in metadata for d in row["unclipped_residuals"]),
              "history": history, "elapsed_seconds": time.monotonic() - started}
    (audit_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"checkpoint={output} best_validation_accuracy={best:.4f}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("checkpoints/cnn_delay_corrector.pth"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    train(args.output, args.epochs, args.seed, dataset=args.dataset, device=args.device)


if __name__ == "__main__":
    main()
