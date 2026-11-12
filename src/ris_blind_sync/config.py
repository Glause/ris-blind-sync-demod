from dataclasses import dataclass


@dataclass
class SimulationConfig:
    # Radar / waveform (aligned with Matlab expp_2bit_W.m)
    c: float = 3e8
    prt: float = 80e-6
    tp: float = 8e-6
    bandwidth: float = 10e6
    wavelength: float = 3e-2
    vr: float = 0.0
    snr_db: float = 0.0

    # Modulation
    f_modulation: float = 1e6
    module_type: int = 1  # 0 periodic, 1 random, 2 hybrid

    # Window estimation
    max_am_iter: int = 4
    centroid_half_width: int = 2
    local_search_half_width: int = 4
    gate_half_width_ratio: float = 0.5
    coherence_mix_weight: float = 0.2
    expp_inner_iter: int = 60

    # LS-EXPP-I (used for val m_init precompute only; train uses sign-init)
    alpha_tv: float = 4.0
    ls_outer_iter: int = 2
    ls_inner_iter: int = 30

    # Reproducibility
    seed: int = 1234

    # Unfolding training
    unfolding_layers: int = 8
    unfold_hidden_dim: int = 128
    unfold_lr: float = 1e-3   # fixed LR, no scheduler
    unfold_epochs: int = 80
    unfold_batch_size: int = 64
    grad_clip_norm: float = 2.0

    # Dataset paths
    data_dir: str = "./data"
    train_dataset_name: str = "train_dataset_v2.npz"
    val_dataset_prefix: str = "val_snr"

    # Dataset size
    train_num_samples: int = 12000
    val_num_samples_per_snr: int = 1200

    # Parallel workers for dataset generation (0 = use all CPU cores)
    num_workers: int = 0

    # SNR lists
    train_snr_list: tuple = (-4.0, -2.0, 0.0, 2.0)
    eval_snr_list: tuple = (-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10)


V2Config = SimulationConfig
