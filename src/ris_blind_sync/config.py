from dataclasses import dataclass


@dataclass(frozen=True)
class SimulationConfig:
    """Parameters of the single-pulse synthetic observation model."""
    c: float = 3e8
    prt: float = 80e-6
    tp: float = 8e-6
    bandwidth: float = 10e6
    wavelength: float = 3e-2
    vr: float = 0.0
    snr_db: float = 0.0
    f_modulation: float = 1e6
    module_type: int = 1
    seed: int = 1234
