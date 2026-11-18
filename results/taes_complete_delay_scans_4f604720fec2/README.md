# Complete delay scans on all 200 locked test seeds

This directory supplements campaign `4f604720fec2`. The original 78-seed complete scans are reused. The remaining 122 seeds use the same six SNRs and two gain conditions, yielding 1464 supplementary observations. Each observation has five deterministic AM-DP repeats and one full-delay EXPP-I run. Every natural run visits all 2881 legal windows. The input arrays and solver configuration come from the original locked campaign.

From the repository root, use the original campaign Python environment:

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B reports/taes_manuscript_consolidation/complete_delay_scans.py --limit 432
python -B reports/taes_manuscript_consolidation/summarize_complete_scans.py
python -B reports/taes_manuscript_consolidation/presentation.py
```

Invoke the first command repeatedly to finish any pending observations. Completed outputs are retained on restart. For aggregation alone, use the committed `natural_runs.jsonl.gz` and the original frozen base and independent run JSON. The individual new window traces and hard decisions remain in the local `records/` directory. The archive supplies all record-level metric and timing rows needed for the paper. See the consolidation report for phase and paired-interval results.
