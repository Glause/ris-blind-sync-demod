"""Complete the missing natural scans using the original inputs and solvers."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import io
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

from research.taes_baseline_redesign.campaign_fast import full_scan
from research.taes_baseline_redesign.campaign_memory import measured
from research.taes_baseline_redesign.campaign_worker import initialize, metric

from aggregate import RESULTS_ROOT

SOURCE = RESULTS_ROOT / "taes_baseline_redesign_campaign_4f604720fec2"
OUTPUT = RESULTS_ROOT / "taes_complete_delay_scans_4f604720fec2"
LOCK = json.loads((SOURCE / "locked_config.json").read_text())
OLD_SEEDS = set(LOCK["natural_am_seeds"])
assert OLD_SEEDS == set(LOCK["natural_expp_seeds"])


def run_record(entry):
    phase, snr, seed = (entry[key] for key in ("phase", "snr", "seed"))
    path = SOURCE / entry["file"]
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == entry["sha256"], path
    with np.load(io.BytesIO(data)) as raw:
        case = {key: raw[key] for key in ("y", "x", "truth", "k_true")}
    rows, traces = [], {}
    count = len(case["y"])-len(case["x"])+1
    for method, tag, options, seeds in [
        ("AM-DP", "am_dp", LOCK["AM"], LOCK["optimizer_seeds"]),
        ("Full-delay EXPP-I", "expp", {}, [0]),
    ]:
        for optimizer_seed in seeds:
            def solve():
                kwargs = {"iterations": options["iterations"], "starts": options["starts"]} if options else {}
                return full_scan(case["y"], case["x"], method=tag, seed=optimizer_seed,
                                 seconds=None, order_mode="stci", **kwargs)
            result, elapsed, memory = measured(solve)
            assert result["complete_scan"] and result["visited"] == count, (phase, snr, seed, method)
            assert np.isfinite(result["window_objectives"]).all()
            row, hard = metric(case, result["k"], result["hard"])
            assert abs(row["objective"]-result["objective"]) < 1e-8
            rows.append(row | dict(method=method, optimizer_seed=optimizer_seed, budget="natural",
                                   seconds=elapsed, status=result["status"], work=result["work"],
                                   coverage=result["coverage"], visited=count, complete_scan=True,
                                   **memory))
            key = f"{tag}_{optimizer_seed}"
            for field in ("trajectory", "window_objectives", "window_iterations"):
                traces[f"{key}_{field}"] = result[field]
            traces[f"{key}_hard"] = hard
            if tag == "am_dp" and optimizer_seed == seeds[0]:
                traces[f"{key}_window_conditional_trajectories"] = result["window_conditional_trajectories"]
    am_rows = rows[:len(LOCK["optimizer_seeds"])]
    assert len({(row["k"], row["objective"], row["accuracy"]) for row in am_rows}) == 1
    stem = OUTPUT / "records" / f"{phase}_{snr}_{seed}"
    traces_temp = stem.with_suffix(".npz.tmp")
    with traces_temp.open("wb") as f:
        np.savez_compressed(f, **traces)
    traces_temp.replace(stem.with_suffix(".npz"))
    metadata = dict(lock_id=LOCK["lock_id"], phase=phase, snr=snr, seed=seed,
                    input_sha256=entry["sha256"], rows=rows)
    metadata_temp = stem.with_suffix(".json.tmp")
    metadata_temp.write_text(json.dumps(metadata, allow_nan=False) + "\n")
    metadata_temp.replace(stem.with_suffix(".json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=LOCK["workers_per_stage"])
    parser.add_argument("--limit", type=int, help="Number of pending observations to run in this invocation")
    args = parser.parse_args()
    (OUTPUT / "records").mkdir(parents=True, exist_ok=True)
    manifest = json.loads((SOURCE / "input_manifest.json").read_text())
    assert manifest["lock_id"] == LOCK["lock_id"]
    tasks = [entry for entry in manifest["records"] if entry["seed"] not in OLD_SEEDS]
    pending = [entry for entry in tasks if not (OUTPUT/"records"/Path(entry["file"]).with_suffix(".json").name).exists()]
    assert len(tasks) == 122*6*2
    previously_completed = len(tasks)-len(pending)
    if args.limit is not None:
        pending = pending[:args.limit]
    expected_cpu = set(LOCK["worker_cpus"])
    import os
    assert expected_cpu <= os.sched_getaffinity(0)
    print(f"Natural scans: {previously_completed}/{len(tasks)} already present. {args.workers} workers.", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=initialize, initargs=(LOCK, str(OUTPUT))) as pool:
        futures = {pool.submit(run_record, entry): entry for entry in pending}
        for j, future in enumerate(as_completed(futures), start=1):
            try:
                future.result()
            except Exception as error:
                raise RuntimeError(f"Scan failed for {futures[future]}") from error
            if j==1 or j % 12 == 0 or j == len(pending):
                print(f"{previously_completed+j}/{len(tasks)} finished; "
                      f"{time.perf_counter()-started:.1f} s since start", flush=True)


if __name__ == "__main__":
    main()
