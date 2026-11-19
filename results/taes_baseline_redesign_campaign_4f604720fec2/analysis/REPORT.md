# TAES independent baseline campaign report

Locked ID: `4f604720fec2`. Paper and historical outputs were not modified.

All signal seeds, configurations, code hashes and checkpoint identities were committed before test generation. Optimizer seeds 0–4 are averaged within each signal, not selected by accuracy. Oracle and fixed-window NLP are diagnostic groups.

## Full-cohort natural-completion results

| Phase | Method | n | Hit % | Accuracy % | MAE | Mean ms |
|---|---|---:|---:|---:|---:|---:|
|positive_real|Proposed|1200|84.083|88.264|0.6133333333333334|258.13|
|positive_real|GA|1200|35.650|65.043|2.4876666666666662|5170.89|
|positive_real|MF|1200|2.583|33.260|10.510000000000002|22.47|
|positive_real|STCI-only|1200|35.750|58.427|1.3291666666666668|89.66|
|positive_real|STCI+LS|1200|35.750|69.754|1.3291666666666668|94.83|
|positive_real|CNN-mean:positive_real|1200|92.972|91.485|0.30000000000000016|265.78|
|positive_real|CNN-mean:uniform_phase|1200|86.528|90.718|0.30111111111111144|265.45|
|positive_real|Oracle|1200|100.000|93.886|0.0|5.61|
|uniform_phase|Proposed|1200|82.333|87.442|0.7475000000000002|252.26|
|uniform_phase|GA|1200|34.167|64.789|2.5251666666666663|5162.37|
|uniform_phase|MF|1200|2.917|33.897|10.025833333333335|20.36|
|uniform_phase|STCI-only|1200|34.167|58.211|1.3975000000000009|80.90|
|uniform_phase|STCI+LS|1200|34.167|69.243|1.3975000000000009|86.26|
|uniform_phase|CNN-mean:positive_real|1200|43.944|70.082|1.8463888888888886|260.00|
|uniform_phase|CNN-mean:uniform_phase|1200|85.667|90.599|0.3658333333333336|259.65|
|uniform_phase|Oracle|1200|100.000|94.100|0.0|5.77|

## Matched natural-scan subset (never mixed with full cohort)

| Phase | Method | n | Hit % | Accuracy % | Coverage |
|---|---|---:|---:|---:|---:|
|positive_real|Proposed|468|85.470|88.986|None|
|positive_real|GA|468|33.547|65.462|None|
|positive_real|AM-DP|468|61.752|74.893|1.0|
|positive_real|Full-delay EXPP-I|468|85.684|88.714|1.0|
|uniform_phase|Proposed|468|84.829|88.949|None|
|uniform_phase|GA|468|41.026|66.916|None|
|uniform_phase|AM-DP|468|60.684|74.367|1.0|
|uniform_phase|Full-delay EXPP-I|468|85.684|88.934|1.0|

## Statistics and limitations

See primary_tests.json for eight prespecified pooled co-primary comparisons, Holm adjusted p-values, pointwise 95% intervals and conservative 99.375% family intervals. Per-SNR intervals are descriptive, not multiplicity-adjusted.
All ablation tables, own/common-hit denominators, runtime P50/P95, memory, status counts and coverage appear in all_summary.csv and summary.json. Candidate failures and all record IDs are retained, including cases where Proposed is worse.
Low/medium/high runs are separate billed runs. Scans interrupted by cooperative deadlines remain budget outputs with visited count and coverage. Natural results are algorithm-defined completion, not joint global certificates.
Trust-constr is an inner-solver control and its local/nonconverged/infeasible stage results are retained. It is excluded from blind-receiver main tables. IPOPT is optional unavailable.
All timing is CPU single-thread pinned execution; multi-worker resource contention and memory sampling affect wall clock. JIT and checkpoint warmup are excluded from per-record latency but recorded per worker. No speed conclusion is inferred solely from implementation differences.
Sampled process RSS includes loaded libraries and six CNNs in base workers; it is not isolated solver allocator memory. Both absolute RSS and sampled increments are reported. Short-lived allocation peaks can be missed.
Historical training records/epochs/device and checkpoint hashes are retained. Original logs do not provide training wall time, which is reported unavailable rather than concealed or invented.
The qualitative case was fixed on validation (seed 120000, -2 dB), not selected from successful test cases. No test-dependent model family, SNR gate, seed interval or winner was selected.

This report is for author review. It does not authorize rewriting paper claims. Scientific Agent Skills methodology attribution: Kassis, Agarwal, He, Patel, Brueckner (2026), https://arxiv.org/abs/2609.00065 ; not added to manuscript bibliography.
