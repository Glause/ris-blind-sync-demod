"""Combine the original and supplemented full-delay runs on 200 seeds."""
from collections import defaultdict
import gzip
import hashlib
import json

import numpy as np

from aggregate import ROOT, OUT, SNRS, read
from complete_delay_scans import OUTPUT, OLD_SEEDS, LOCK
from research.taes_baseline_redesign.archive_outputs import open_independent_result
from research.taes_baseline_redesign.campaign_analysis import bootstrap_summary

COMPARED = ("Proposed", "GA", "AM-DP", "Full-delay EXPP-I")
SCANS = COMPARED[2:]
METRICS = ("Hit_percent", "Modulation_Accuracy", "Delay_MAE")


def describe(draws):
    return np.quantile(draws, [.025, .975]).tolist()


def frozen_rows(stream, next_key):
    """Read the original metadata and rows before the large per-run traces."""
    marker = f', "{next_key}":'.encode()
    prefix = bytearray()
    for chunk in iter(lambda: stream.read(65536), b""):
        prefix.extend(chunk)
        end = prefix.find(marker)
        if end != -1:
            stream.seek(-512, 2)
            tail = stream.read()
            assert json.dumps(LOCK["lock_id"]).encode() in tail
            return json.loads(prefix[:end] + b"}")
    raise ValueError(f"Missing {next_key} field")


def main():
    manifest = read(ROOT / "input_manifest.json")
    rows = {method: {} for method in COMPARED}
    sources = {}
    round_objectives = []
    archive_entries = {}
    archive = OUTPUT / "natural_runs.jsonl.gz"
    if archive.exists():
        with gzip.open(archive, "rt") as stream:
            archive_entries = {item["name"]: item["record"] for item in map(json.loads, stream)}
    for entry in manifest["records"]:
        phase, seed, snr = (entry[k] for k in ("phase", "seed", "snr"))
        key = (phase, seed, snr)
        name = f"{phase}_{snr}_{seed}.json"
        with (ROOT / "base" / name).open("rb") as stream:
            base = frozen_rows(stream, "recall")
        assert (base["phase"], base["seed"], base["snr"]) == key
        base_methods = {r["method"]: r for r in base["rows"]}
        rows["Proposed"][key] = [base_methods["Proposed"]]
        round_objectives.append([base_methods[f"rounds:{i}"]["objective"] for i in (1, 2, 3)])
        with open_independent_result(ROOT, name) as stream:
            frozen = frozen_rows(stream, "traces")
        assert (frozen["phase"], frozen["seed"], frozen["snr"]) == key
        rows["GA"][key] = [r for r in frozen["rows"] if r["method"]=="GA" and r["budget"]=="natural"]
        if seed in OLD_SEEDS:
            scan_source = frozen
        else:
            path = OUTPUT / "records" / name
            if path.exists():
                serialized = path.read_text().rstrip("\n")
                if name in archive_entries:
                    assert serialized == archive_entries[name]
                archive_entries[name] = serialized
            else:
                serialized = archive_entries[name]
            scan_source = json.loads(serialized)
            assert scan_source["input_sha256"] == entry["sha256"]
            assert (scan_source["phase"], scan_source["seed"], scan_source["snr"],
                    scan_source["lock_id"]) == (*key, LOCK["lock_id"])
            sources[name] = hashlib.sha256((serialized+"\n").encode()).hexdigest()
        for method, count in [(SCANS[0], 5), (SCANS[1], 1)]:
            scans = [r for r in scan_source["rows"] if r["method"]==method and r["budget"]=="natural"]
            assert len(scans)==count and all(r["complete_scan"] and r["visited"]==2881
                                              and r["coverage"]==1.0 and r["feasible_output"] for r in scans)
            rows[method][key] = scans
        assert len(rows["Proposed"][key]) == 1 and len(rows["GA"][key]) == 5
    assert len(sources)==1464 and all(len(v)==2400 for v in rows.values())
    proposed_rows = {key: run[0] for key,run in rows["Proposed"].items()}
    rounds = []
    for j, delta in enumerate(np.diff(np.asarray(round_objectives), axis=1).T, start=1):
        rounds.append(dict(previous_round=j, next_round=j+1, tolerance=1e-8,
                           decreased=int(np.sum(delta < -1e-8)), unchanged=int(np.sum(np.abs(delta) <= 1e-8)),
                           increased=int(np.sum(delta > 1e-8))))
    results, comparisons, phase_differences = {}, {}, {}
    for snr in ("pooled", *SNRS):
        draws_at_snr = {}
        objectives_at_snr = {}
        rng = np.random.default_rng(1729)
        n_seeds = len(LOCK["test_seeds"])
        weights = rng.multinomial(n_seeds, np.full(n_seeds, 1/n_seeds), size=10000)/n_seeds
        for method, observations in rows.items():
            sub = {k: v for k, v in observations.items() if snr=="pooled" or k[2]==snr}
            per_seed = defaultdict(list)
            for key, runs in sub.items():
                per_seed[key[1]].append(np.mean([r["objective"] for r in runs]))
            assert len(per_seed)==200 and all(len(v)==(12 if snr=="pooled" else 2) for v in per_seed.values())
            result, _, draws = bootstrap_summary(sub, proposed_rows)
            objective_draws = weights @ np.array([np.mean(per_seed[k]) for k in sorted(per_seed)])
            result["Objective_CI95"] = describe(objective_draws)
            objectives_at_snr[method] = objective_draws
            results[f"{method}|{snr}"] = result
            draws_at_snr[method] = draws
            if snr=="pooled":
                phase_stats = [
                    bootstrap_summary({k: v for k,v in sub.items() if k[0]==phase}, proposed_rows)
                    for phase in LOCK["phases"]
                ]
                phase_differences[method] = {
                    metric: dict(positive_real=phase_stats[0][0][metric]["estimate"],
                                 uniform_phase=phase_stats[1][0][metric]["estimate"],
                                 delta_CI95=describe(phase_stats[1][2][:,j]-phase_stats[0][2][:,j]))
                    for j,metric in enumerate(METRICS)
                }
        for baseline in COMPARED[1:]:
            comparisons[f"{baseline}|{snr}"] = {
                metric: describe(draws_at_snr["Proposed"][:,j]-draws_at_snr[baseline][:,j])
                for j,metric in enumerate(METRICS)
            }
            comparisons[f"{baseline}|{snr}"]["Objective"] = describe(
                objectives_at_snr["Proposed"]-objectives_at_snr[baseline])
    if not archive.exists():
        with gzip.GzipFile(filename=str(archive), mode="wb", mtime=0) as stream:
            for name, record in sorted(archive_entries.items()):
                stream.write((json.dumps(dict(name=name, record=record))+"\n").encode())
    (OUT / "complete_scan_summary.json").write_text(json.dumps(dict(
        lock_id=LOCK["lock_id"], reused_observations=936, new_observations=1464,
        groups=results, paired_differences_ci95=comparisons, phase_differences=phase_differences,
        round_objective_directions=rounds),
        indent=2, allow_nan=False)+"\n")
    (OUT / "complete_scan_records.sha256").write_text("".join(f"{h}  {p}\n" for p,h in sorted(sources.items())))


if __name__=="__main__":
    main()
