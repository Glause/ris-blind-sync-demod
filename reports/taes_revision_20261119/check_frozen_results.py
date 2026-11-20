"""Recompute secondary comparisons from the frozen per-record and per-window outputs."""
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from research.taes_baseline_redesign.archive_outputs import open_independent_result

RESULTS_ROOT = Path("archive/results") if Path("archive/results/taes_baseline_redesign_campaign_4f604720fec2/base").is_dir() else Path("results")
CAMPAIGN = RESULTS_ROOT / "taes_baseline_redesign_campaign_4f604720fec2"
SCANS = RESULTS_ROOT / "taes_complete_delay_scans_4f604720fec2"


def main():
    winners_changed = 0
    rounds = 0
    fixes = harms = changed = 0
    clusters = defaultdict(lambda: defaultdict(list))
    flips = defaultdict(lambda: np.zeros((3, 2), dtype=int))
    records = 0
    for path in sorted((CAMPAIGN / "base").glob("*.json")):
        base = json.loads(path.read_text())
        rows = {row["method"]: row for row in base["rows"]}
        proposed = rows["Proposed"]
        scan = (SCANS / "records" / path.name).with_suffix(".npz")
        if scan.is_file():
            with np.load(scan) as arrays:
                objectives = arrays["expp_0_window_objectives"]
        else:
            with open_independent_result(CAMPAIGN, scan.name) as stream:
                packed_arrays = BytesIO(stream.read())
            with np.load(packed_arrays) as arrays:
                objectives = arrays["FullEXPP_natural_window_objectives"]
        assert len(objectives) == 2881 and np.isfinite(objectives).all()
        for stage in base["variant_traces"]["Proposed"]:
            delays = np.array(stage["selected"])
            winners_changed += int(delays[np.argmin(objectives[delays])] != stage["selected_delay"])
            rounds += 1
        best = int(np.argmin(objectives))
        changed += int(best != proposed["k"])
        fixes += int(best == base["k_true"] and not proposed["hit"])
        harms += int(best != base["k_true"] and proposed["hit"])
        for family in ("positive_real", "uniform_phase"):
            key = (base["phase"], family)
            nets = [rows[f"CNN:{family}:{i}"] for i in range(3)]
            clusters[key][base["seed"]].append(np.mean([n["accuracy"] for n in nets]) - proposed["accuracy"])
            for i, net in enumerate(nets):
                flips[key][i] += [net["hit"] and not proposed["hit"], proposed["hit"] and not net["hit"]]
        records += 1
    assert records == 2400 and rounds == 7200
    print("records, rounds, local winners changed, global changes, fixes, harms")
    print(records, rounds, winners_changed, changed, fixes, harms)
    for key, by_seed in sorted(clusters.items()):
        assert len(by_seed) == 200 and all(len(v) == 6 for v in by_seed.values())
        vector = [np.mean(by_seed[i]) for i in sorted(by_seed)]
        weights = np.random.default_rng(1729).multinomial(200, np.full(200, 1 / 200), size=10000)
        ci = np.quantile(weights @ vector / 200, [.025, .975])
        print(*key, "delta and CI", np.round([np.mean(vector), *ci], 4),
              "fix/harm by initialization", flips[key].tolist())


if __name__ == "__main__":
    main()
