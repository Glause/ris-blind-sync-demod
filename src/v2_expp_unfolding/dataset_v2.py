from __future__ import annotations

import multiprocessing as mp
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .config_v2 import V2Config
from .signal_model_v2 import generate_synthetic_case
from .optimization_core_v2 import (
    build_sliding_matrix,
    stci_coarse_localization,
    one_dim_expp,
    refine_window_position,
    ls_expp_i,
)


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _m_sign_init(y_aligned: np.ndarray, x: np.ndarray) -> np.ndarray:
    s = y_aligned * np.conj(x)
    phi = np.angle(np.sum(s ** 4)) / 4
    s_rot = s * np.exp(-1j * phi)
    m0 = np.sign(np.real(s_rot)) + 1j * np.sign(np.imag(s_rot))
    zero_mask = (np.real(m0) == 0) & (np.imag(m0) == 0)
    m0[zero_mask] = 1 + 1j
    return m0.astype(np.complex64)


def estimate_window_math(y: np.ndarray, x: np.ndarray, cfg: V2Config) -> int:
    M = len(x)
    Y = build_sliding_matrix(y, M)
    _, k_init = stci_coarse_localization(Y, x)
    m_for_corr = _m_sign_init(Y[:, k_init], x)
    gate_half_width = max(1, int(M * cfg.gate_half_width_ratio))
    w_prob, k_raw = one_dim_expp(
        Y=Y, x=x, m_opt=m_for_corr,
        k_center=k_init, gate_half_width=gate_half_width,
        inner_iter=cfg.expp_inner_iter,
    )
    k_est = refine_window_position(
        w_prob=w_prob, Y=Y, x=x, m_opt=m_for_corr, k_raw=k_raw,
        centroid_half_width=cfg.centroid_half_width,
        local_search_half_width=cfg.local_search_half_width,
        coherence_mix_weight=cfg.coherence_mix_weight,
    )
    return int(k_est)


def math_init_from_aligned(y_aligned: np.ndarray, x: np.ndarray, cfg: V2Config) -> np.ndarray:
    """Sign-init followed by fast LS-EXPP-I (for val precompute)."""
    m0 = _m_sign_init(y_aligned, x)
    m_math, _ = ls_expp_i(
        y_aligned=y_aligned, x=x, m_init=m0.astype(np.complex128),
        alpha_tv=cfg.alpha_tv,
        outer_iter=max(1, int(cfg.ls_outer_iter)),
        inner_iter=max(1, int(cfg.ls_inner_iter)),
    )
    return m_math.astype(np.complex64)


def _save_npz(path: Path, payload: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


# ---------------------------------------------------------------------------
# Per-sample worker functions (must be top-level for multiprocessing)
# ---------------------------------------------------------------------------

def _train_worker(args: Tuple) -> Dict:
    """Generate ONE training sample. Uses sign-init only (fast)."""
    cfg_dict, base_seed, idx, snr = args
    cfg = V2Config(**cfg_dict)
    local_cfg = V2Config(**{**cfg_dict, "seed": base_seed + idx, "snr_db": snr})
    case = generate_synthetic_case(local_cfg)

    y, x, m_true = case["y"], case["x"], case["m_true"]
    M, k_true = case["M"], case["n_delay_true_1based"] - 1

    y_aligned = y[k_true:k_true + M] if (k_true + M <= len(y)) else y[:M]
    m_init = _m_sign_init(y_aligned, x)  # sign-init only — instant

    return {
        "y_aligned_true": y_aligned.astype(np.complex64),
        "x": x.astype(np.complex64),
        "m_true": m_true.astype(np.complex64),
        "m_init_sign": m_init.astype(np.complex64),
        "k_true": np.int32(k_true),
        "snr_db": np.float32(snr),
    }


def _val_worker(args: Tuple) -> Dict:
    """Generate ONE val sample. Runs window estimation + fast LS init."""
    cfg_dict, base_seed, idx, snr = args
    local_cfg = V2Config(**{**cfg_dict, "seed": base_seed + 200000 + idx, "snr_db": float(snr)})
    case = generate_synthetic_case(local_cfg)

    y, x, m_true = case["y"], case["x"], case["m_true"]
    M, k_true = case["M"], case["n_delay_true_1based"] - 1

    k_est = estimate_window_math(y, x, local_cfg)

    y_est = y[k_est:k_est + M] if (k_est + M <= len(y)) else y[:M]
    y_oracle = y[k_true:k_true + M] if (k_true + M <= len(y)) else y[:M]

    m_init_est = math_init_from_aligned(y_est, x, local_cfg)
    m_init_oracle = math_init_from_aligned(y_oracle, x, local_cfg)

    return {
        "x": x.astype(np.complex64),
        "m_true": m_true.astype(np.complex64),
        "y_aligned_est": y_est.astype(np.complex64),
        "y_aligned_oracle": y_oracle.astype(np.complex64),
        "m_init_math_est": m_init_est.astype(np.complex64),
        "m_init_math_oracle": m_init_oracle.astype(np.complex64),
        "k_true": np.int32(k_true),
        "k_est": np.int32(k_est),
        "snr_db": np.float32(snr),
    }


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------

def _n_workers(cfg: V2Config) -> int:
    n = cfg.num_workers if cfg.num_workers > 0 else max(1, mp.cpu_count() - 1)
    return n


def generate_train_dataset(cfg: V2Config) -> Path:
    out_path = Path(cfg.data_dir) / cfg.train_dataset_name
    n = cfg.train_num_samples
    snr_list = list(cfg.train_snr_list)

    tasks = [
        (cfg.__dict__, cfg.seed, i, float(snr_list[i % len(snr_list)]))
        for i in range(n)
    ]

    nw = _n_workers(cfg)
    print(f"[train] generating {n} samples using {nw} workers...")

    with mp.Pool(nw) as pool:
        results: List[Dict] = []
        for j, r in enumerate(pool.imap_unordered(_train_worker, tasks, chunksize=64)):
            results.append(r)
            if (j + 1) % 1000 == 0:
                print(f"[train] {j + 1}/{n}")

    # Sort not required for training; keep as-is
    keys = list(results[0].keys())
    payload = {k: np.stack([r[k] for r in results], axis=0) for k in keys}
    _save_npz(out_path, payload)
    print(f"[train] saved -> {out_path}")
    return out_path


def generate_val_dataset_for_snr(cfg: V2Config, snr_db: float) -> Path:
    snr_tag = f"{int(snr_db):+d}".replace("+", "p").replace("-", "m")
    out_path = Path(cfg.data_dir) / f"{cfg.val_dataset_prefix}_{snr_tag}.npz"
    n = cfg.val_num_samples_per_snr

    tasks = [
        (cfg.__dict__, cfg.seed, i, snr_db)
        for i in range(n)
    ]

    nw = _n_workers(cfg)
    print(f"[val {snr_db:+.1f} dB] generating {n} samples using {nw} workers...")

    with mp.Pool(nw) as pool:
        results: List[Dict] = []
        for j, r in enumerate(pool.imap_unordered(_val_worker, tasks, chunksize=32)):
            results.append(r)
            if (j + 1) % 400 == 0:
                print(f"[val {snr_db:+.1f} dB] {j + 1}/{n}")

    keys = list(results[0].keys())
    payload = {k: np.stack([r[k] for r in results], axis=0) for k in keys}
    _save_npz(out_path, payload)
    print(f"[val {snr_db:+.1f} dB] saved -> {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Load helper
# ---------------------------------------------------------------------------

def load_npz(path) -> Dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as data:
        return {k: data[k] for k in data.files}
