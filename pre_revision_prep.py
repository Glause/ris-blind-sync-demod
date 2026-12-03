"""Pre-revision prep: extract current figures and tables, prepare placeholders for new ones."""
import os, json
import numpy as np
from pathlib import Path

proj_root = Path("/d/0gzh/0盲同步解调优化/ris-blind-sync-demod")
results_dir = proj_root / "results"
dev_seed0 = 5_550_000

# Current locked campaign metadata
LOCKED_CAMPAIGN = {
    "seed_range": (1001000, 1001199),
    "num_records": 200,
    "snrs": [-4, -2, 0, 2, 4, 6],
    "gain_conditions": ["positive_real", "random_phase"],
    "total_paired_records": 2400,
}

# Layer-2 campaign will use different seeds (5550000+) but same structure
LAYER2_STRUCTURE = {
    "dev_seed0": dev_seed0,
    "holds_times_samples": [10, 20, 40],
    "snrs": [-6, -4, -2, 0],
    "records_per_cell": 50,
    "betas_to_test": [2.5, 3.0, 3.5, 4.3, 5.0, 6.0, 7.0, 8.0],
}

# Mapping of old table/figure names to new ones
REMAPPING = {
    "tab:paired_main": "tab:layer2_main",  # Will have Viterbi + Potts instead of EXPP
    "tab:search_progress": "tab:layer2_progress",  # Same structure, different method
    "tab:holding": "tab:layer2_holding",  # Potts prior consistency
    "tab:campaign_cnn": "tab:layer2_cnn_optional",  # Downgraded to optional
    "fig:paired_performance": "fig:layer2_performance",
    "fig:delay_mae": "fig:layer2_delay_mae",
    "fig:campaign_single_record": "fig:layer2_validation_single",
}

# Tables that will be new or heavily changed
NEW_TABLES = {
    "tab:prior_comparison": "Potts (β) vs Quadratic (α=6) on aligned windows",
    "tab:beta_sensitivity": "β sensitivity across T_hold and SNR",
    "tab:viterbi_vs_expp": "Viterbi DP vs EXPP-I on same candidate set",
    "tab:initialization_ablation": "Viterbi initializer comparison (magnitude vs grid vs EXPP warm-start)",
}

# Checkpoint: metadata summary
checkpoint = {
    "locked_campaign": LOCKED_CAMPAIGN,
    "layer2_structure": LAYER2_STRUCTURE,
    "table_remapping": REMAPPING,
    "new_tables_planned": NEW_TABLES,
    "timestamp": __import__("datetime").datetime.now().isoformat(),
}

out_dir = proj_root / "sandbox" / "revision_prep"
out_dir.mkdir(parents=True, exist_ok=True)
with open(out_dir / "pre_revision_checkpoint.json", "w") as f:
    json.dump(checkpoint, f, indent=2)

print("[OK] Pre-revision checkpoint written")
print("[OK] Table remapping logged")
print("[OK] Waiting for full_validation.py to complete...")
