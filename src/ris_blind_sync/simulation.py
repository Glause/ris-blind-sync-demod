import numpy as np
from .config import SimulationConfig


def generate_synthetic_case(cfg: SimulationConfig):
    rng = np.random.default_rng(cfg.seed)

    mu = cfg.bandwidth / cfg.tp
    fs = 4 * cfg.bandwidth
    ts = 1 / fs
    M = int(np.fix(cfg.tp / ts))
    N = int(np.fix(cfg.prt / ts))

    t0 = np.arange(M) / M * cfg.tp

    R = (rng.random() + 5) * 1e3
    fd = 2 * cfg.vr / cfg.wavelength
    delay_time = 2 * R / cfg.c
    n_delay = int(np.round(delay_time / ts))

    x = np.exp(1j * np.pi * mu * t0**2)

    y_clean = np.zeros(N, dtype=np.complex128)
    if n_delay + M <= N:
        y_clean[n_delay:n_delay + M] = x * np.exp(1j * 2 * np.pi * fd * t0)

    # 2-bit modulation in-pulse
    phases = np.array([0, np.pi / 2, np.pi, 1.5 * np.pi])
    n_split = max(1, int(2 * cfg.tp * cfg.f_modulation))
    n_meta = max(1, int(M / n_split))
    rd = np.tile(phases, max(1, int(M / n_meta / 2)))

    m = np.zeros(M, dtype=np.complex128)
    ind = 0
    phase_tmp = 0.0
    for i in range(M):
        if (i % n_meta) == 0:
            ind += 1
            if cfg.module_type == 1:
                phase_tmp = phases[rng.integers(0, len(phases))]
            elif cfg.module_type == 0:
                phase_tmp = rd[(ind - 1) % len(rd)]
            else:
                phase_tmp = phases[rng.integers(0, len(phases))] + rd[(ind - 1) % len(rd)]
        m[i] = np.exp(1j * phase_tmp)

    if n_delay + M <= N:
        y_clean[n_delay:n_delay + M] *= m

    gain = 10 ** (cfg.snr_db / 20)
    noise = (rng.normal(size=N) + 1j * rng.normal(size=N)) / np.sqrt(2)
    y = gain * y_clean + noise

    return {
        "y": y,
        "x": x,
        "m_true": m,
        "N": N,
        "M": M,
        "n_delay_true_1based": n_delay + 1,
        "fs": fs,
    }
