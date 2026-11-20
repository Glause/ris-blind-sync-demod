"""Reaggregate frozen records for presentation. Run from repository root."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from research.taes_baseline_redesign.archive_outputs import open_independent_result
from research.taes_baseline_redesign.campaign_analysis import bootstrap_summary

RESULTS_ROOT = Path("archive/results") if Path("archive/results/taes_baseline_redesign_campaign_4f604720fec2/base").is_dir() else Path("results")
ROOT = RESULTS_ROOT / "taes_baseline_redesign_campaign_4f604720fec2"
OUT = Path(__file__).resolve().parent
SNRS = [-4, -2, 0, 2, 4, 6]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    lock = read(ROOT / "locked_config.json")
    summary = read(ROOT / "analysis/summary.json")
    matched = read(ROOT / "analysis/matched_natural_scan_cohort.json")
    groups = defaultdict(dict)
    proposed = {}
    recall = defaultdict(list)
    sources = {}
    for phase in lock["phases"]:
        for snr in SNRS:
            for seed in lock["test_seeds"]:
                key = (phase, seed, snr)
                name = f"{phase}_{snr}_{seed}.json"
                base_path = ROOT / "base" / name
                independent_path = ROOT / "independent" / name
                sources[str(base_path.relative_to(ROOT))] = digest(base_path)
                with open_independent_result(ROOT, independent_path.name) as stream:
                    data = stream.read()
                sources[str(independent_path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
                base, independent = read(base_path), json.loads(data)
                for record in (base, independent):
                    assert (record["phase"], record["seed"], record["snr"]) == key
                    assert record["lock_id"] == lock["lock_id"]
                proposed[key] = next(row for row in base["rows"] if row["method"] == "Proposed")
                for row in base["rows"]:
                    method = row["method"]
                    groups[(method, "natural")][key] = [row]
                    if method.startswith("CNN:"):
                        family = method.split(":")[1]
                        groups[(f"CNN-mean:{family}", "natural")].setdefault(key, []).append(row)
                for row in independent["rows"]:
                    groups[(row["method"], row["budget"])].setdefault(key, []).append(row)
                for row in base["recall"]:
                    recall[row["round"]].append(row)

    results = {}
    checks = 0
    max_error = 0.0
    matched_seeds = set(lock["natural_am_seeds"]) & set(lock["natural_expp_seeds"])
    core = ["Hit_percent", "Modulation_Accuracy", "Delay_MAE", "Own_hit_accuracy",
            "Common_hit_accuracy", "Common_hit_Proposed_accuracy"]
    for (method, budget), records in groups.items():
        scopes = [("all", records)]
        if budget == "natural" and method in ("Proposed", "GA", "AM-DP", "Full-delay EXPP-I"):
            scopes.append(("matched", {key: rows for key, rows in records.items() if key[1] in matched_seeds}))
        for scope, scoped in scopes:
            for snr in ["pooled", *SNRS]:
                subset = {key: rows for key, rows in scoped.items() if snr == "pooled" or key[2] == snr}
                if not subset:
                    continue
                for phase in lock["phases"]:
                    part = {key: rows for key, rows in subset.items() if key[0] == phase}
                    old = (matched[f"{phase}|{method}|{snr}"] if scope == "matched"
                           else summary[f"{phase}|{method}|{budget}|{snr}"])
                    new, _, _ = bootstrap_summary(part, proposed)
                    for metric in core:
                        for field in ("estimate", "CI95"):
                            x, y = new[metric][field], old[metric][field]
                            if x is None or y is None or isinstance(x, list) and None in x:
                                assert x == y
                                continue
                            error = float(np.max(np.abs(np.asarray(x) - np.asarray(y))))
                            assert error < 1e-8, (phase, method, budget, snr, metric, field, error)
                            checks += 1
                            max_error = max(max_error, error)
                    for field in ("own_hit_denominator_runs", "common_hit_denominator_runs", "optimizer_or_network_runs"):
                        assert new[field] == old[field]
                if method.startswith("CNN") or "fixed window" in method:
                    continue
                assert len(subset) == len({(key[1], key[2]) for key in subset}) * len(lock["phases"])
                row, _, _ = bootstrap_summary(subset, proposed)
                results[f"{scope}|{method}|{budget}|{snr}"] = row
    recall_results = []
    for round_number, rows in sorted(recall.items()):
        local = sum(row["true_in_local"] for row in rows)
        top = sum(row["top8"] for row in rows)
        selected = sum(row["selected_hit"] for row in rows)
        recall_results.append(dict(round=round_number, n=len(rows), local=local, top8=top,
                                   selected=selected, failures=[len(rows)-local, local-top, top-selected]))
    for path in ("locked_config.json", "analysis/summary.json", "analysis/matched_natural_scan_cohort.json",
                 "analysis/primary_tests.json", "validation/qualitative_outputs.npz", "validation/qualitative_CNN.npz"):
        sources[path] = digest(ROOT / path)
    for checkpoint in lock["checkpoints"]:
        assert digest(Path(checkpoint["path"])) == checkpoint["sha256"]
    for path, expected in lock["code_hashes"].items():
        assert digest(Path(path)) == expected, path
    (OUT / "paired_summary.json").write_text(json.dumps(dict(
        groups=results, recall=recall_results, numerical_checks=checks, max_error=max_error,
        lock_id=lock["lock_id"], bootstraps=10000, bootstrap_seed=1729,
        checkpoint_hashes={c["path"]: c["sha256"] for c in lock["checkpoints"]}),
        indent=2, allow_nan=False) + "\n")
    (OUT / "frozen_inputs.sha256").write_text("".join(f"{h}  {p}\n" for p, h in sorted(sources.items())))


if __name__ == "__main__":
    main()
