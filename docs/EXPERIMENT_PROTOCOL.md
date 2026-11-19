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

## Frozen reproduction run (2026-11-12)

No solver, simulation, seed, SNR, or training hyperparameter tuning is performed in this run.

- Training: seed 0; 600 original records at each training SNR `-4,-2,0,2`; generation seeds `20000..22399`; 85/15 original-record split; two views per record; 15 epochs, Adam with learning rate 0.001 and batches of 64. Select the first epoch attaining the maximum validation view accuracy. Training and inference share `build_iq_context` without augmentation or preprocessing differences. Record both clipped labels and unclipped residuals.
- Test: 200 records per SNR at all six specified SNRs; seeds `9999..10198`, disjoint from training. The mathematical result and its CNN correction consume the same generated arrays. Do not filter records or choose seeds based on results.
- Uncertainty: 10,000 percentile Bootstrap replicates, seed 1729. Within each SNR, resample matched records jointly. Across SNRs the generator reuses each seed, hence resample the 200 seed clusters jointly across all six SNRs; 1200 records are not 1200 independent simulation draws. Differences are CNN minus mathematical (negative delay MAE differences indicate improvement). These are pointwise 95% intervals, without a simultaneous-coverage claim.
- Conditional accuracy: each method's mean modulation accuracy over its own exact-delay subset. Recompute the two conditional denominators inside each paired replicate; report undefined replicates rather than substituting zero. The common exact-delay subset is an additional descriptive diagnostic, not the primary conditional estimand.
- Preserve generated training features, split membership, view centres, per-epoch logs, selected-epoch validation predictions, checkpoint/hash, test signals and symbol estimates, per-record results, all four metrics, marginal and paired intervals, software versions, source commit, command logs, and artifact hashes.

## TAES extension experiments (2026-11-12)

The prespecified baseline, ablation, centre-supervision, example-selection, and
runtime rules are frozen in `TAES_EXTENSION_PROTOCOL.json` before executing the
extension. This is an explanatory comparison on the previously observed fixed
test set, not a new untouched confirmatory dataset. No diagnostic configuration
will replace the original preset based on test scores. MF and STCI-only use a
common direct phase slicer to define modulation accuracy; the oracle receives
only the true window and uses the same finite modulation solver.
