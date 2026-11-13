"""RIS-assisted AmBC blind synchronization and 2-bit demodulation."""
from .config import SimulationConfig
from .simulation import generate_synthetic_case
from .solver.candidate_search import A2_FINAL_PRESET, TAES_FINAL_PRESET, solve_joint

__all__ = ["SimulationConfig", "generate_synthetic_case", "A2_FINAL_PRESET", "TAES_FINAL_PRESET", "solve_joint"]
