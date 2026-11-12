# DK window-head v1 result (2026-10-13)

MLP on handcrafted features: val_acc 25.4 pct ~ majority baseline. With raw patch + class weights: 11.7 pct. NOT integrated. Next: 1D-CNN on full dechirped context or multi-pulse accumulation.


## Three-way low-SNR push (2026-10-13)

1. m-marginalized GLRT prescreen (use_glrt flag in solver): -4dB m 54.4->54.3 pct, NO gain. Wrong-m is not the prescreen bottleneck.
2. Multi-pulse: majority-vote across pulses 49.7 pct (worse); coherent average of P=4 pulses sharing (k,m): MAE 0.0, hit 100 pct, m 97.4 pct at -4dB. If scene is static, THIS is the answer (+6dB for free).
3. 1D-CNN head (train_cnn1d_v3.py, ctx=160 taps, conv 2-32-64-128): val_acc 84 pct / MAE 0.54. End-to-end (test_cnn_e2e.py) at -4dB: hit 28->50 pct, m 54.4->60.7 pct. Real gain but train/infer distribution mismatch (trained on fast k_raw, applied on final k_est) caps it.

Best single-pulse -4dB now: math + n_starts=3 + CNN correct = 60.7 pct m. Best static-scene: coherent avg = 97.4 pct.

## Matlab V2/V3 port comparison (2026-10-13)

`test_matlab_port.py` compares the current Python solver with two ideas found in the original Matlab `v2/run_v2.m` and `v3/run_v3.m`: burn-in localization using `m=1`, and final local cross-correlation refinement. Test set: 40 deterministic samples per SNR, low-SNR Python preset (`am=3`, `expp=60`, `top_k=8`, `n_starts=3`).

| SNR | Variant | Window MAE | Window hit | m accuracy |
|---:|---|---:|---:|---:|
| -4 dB | current Python | 4.400 | 27.5% | 54.38% |
| -4 dB | burn-in | 6.025 | 20.0% | 50.45% |
| -4 dB | xcorr refinement | 5.550 | 25.0% | 53.19% |
| -4 dB | burn-in + xcorr | 7.175 | 17.5% | 49.26% |
| 0 dB | current Python | 1.075 | 85.0% | 87.24% |
| 0 dB | burn-in | 2.475 | 70.0% | 77.56% |
| 0 dB | xcorr refinement | 5.925 | 70.0% | 78.07% |
| 0 dB | burn-in + xcorr | 7.675 | 55.0% | 68.91% |
| 6 dB | current Python | 0.125 | 97.5% | 98.18% |
| 6 dB | burn-in | 0.850 | 85.0% | 89.65% |
| 6 dB | xcorr refinement | 8.700 | 27.5% | 55.78% |
| 6 dB | burn-in + xcorr | 7.125 | 27.5% | 53.83% |

Conclusion: in this apples-to-apples Python simulation, both Matlab tricks hurt the current solver and are not enabled by default. The current multi-start + candidate sweep is better. The Matlab code remains valuable as the historical baseline, but its objective, indexing, score scale, and update schedule differ from the Python v3 implementation; identical `.m` behavior cannot be inferred from one-to-one code fragments.

