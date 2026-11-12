# Experiment Protocol

## Signal model

- Single LFM pulse: `Tp=8 us`, `B=10 MHz`, `fs=40 MHz`, `M=320`, `N=3200`.
- One unknown integer delay, one complex gain, piecewise-constant four-state phase modulation.
- Additive circular complex Gaussian noise; intra-pulse Doppler is zero.
- This protocol does not include multipath, clutter, carrier offset, phase noise, RIS state errors, or measured data.

## Mathematical solver

The reported A2 configuration is `alpha_tv=6`, `am_iter=3`, `expp_inner=60`, `gate_ratio=0.5`, `search_half=8`, `ls_outer=2`, `ls_inner=60`, and `top_k=8`.

## CNN protocol

Each original training record generates two candidate-centre views: the fast EXPP estimate and the final mathematical estimate. Split original records into train/validation first, then expand views. The inference centre is the final mathematical estimate. The CNN predicts only a delay residual in `[-8,8]`; LS-EXPP-I is rerun at the corrected window.

## Evaluation

- Test SNRs: `-4,-2,0,2,4,6 dB`.
- Default: 200 records per SNR, deterministic seed start 9999.
- Report delay MAE, exact-window hit rate, modulation accuracy after global four-state phase alignment, and conditional modulation accuracy at exact delay.
- When comparing two methods on the same records, compute bootstrap confidence intervals on the per-record paired differences. Separate marginal intervals are not a substitute for paired inference.
- Save the commit SHA, solver configuration, checkpoint hash, software versions, seed range, and evaluation JSON alongside any manuscript result.

## Archived results caveat

The historical CNN checkpoint and the headline 200-trial table were generated before the record-level train/validation split correction. The independent test seeds are disjoint from the training seed range, but the archived validation metric is not a valid result for the corrected split. Retrain and reevaluate before treating the corrected pipeline's validation result as final.
