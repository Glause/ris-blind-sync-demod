"""
Generate offline datasets for deep-unfolding v2.

Outputs in ./data:
- train_dataset_v2.npz   (sign-init, fast to generate)
- val_snr_*.npz          (window estimate + fast LS-EXPP-I init, per SNR)

NOTE: On Windows the 'if __name__ == "__main__":' guard is REQUIRED
for multiprocessing to work correctly.
"""

from pathlib import Path

from v2_expp_unfolding.config_v2 import V2Config
from v2_expp_unfolding.dataset_v2 import generate_train_dataset, generate_val_dataset_for_snr


def main():
    cfg = V2Config()

    data_dir = Path(cfg.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    print(f"Data dir   : {data_dir.resolve()}")
    print(f"Num workers: {cfg.num_workers if cfg.num_workers > 0 else 'auto'}")
    print(
        f"Train      : {cfg.train_num_samples} samples, "
        f"SNR mix = {cfg.train_snr_list}"
    )

    generate_train_dataset(cfg)

    print(f"\nVal per SNR: {cfg.val_num_samples_per_snr} samples")
    for snr in cfg.eval_snr_list:
        generate_val_dataset_for_snr(cfg, float(snr))

    print("\nAll datasets generated.")


if __name__ == "__main__":
    main()
