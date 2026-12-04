# Locked Test Set Comparison Report

## Overview

This report compares the old locked test set (generated 2024-12-04) with the newly regenerated test set using the current TAES_FINAL_PRESET configuration.

**Test Configuration:**
- SNR: -2 dB
- Sample count: 200 (seeds 1001000-1001199)
- Gain modes: positive_real, random_phase

## Current TAES_FINAL_PRESET Configuration

```
alpha_tv: 6.0
am_iter: 3
expp_inner: 60
gate_ratio: 0.5
search_half: 8
ls_outer: 2
ls_inner: 60
top_k: 8
delay_method: direct_argmax
candidate_score: regularized
```

## Results Comparison

### Positive Real Gain Mode

| Metric | Old | New | Δ |
|--------|-----|-----|---|
| Hit rate | **99.5%** | 71.0% | **-28.5%** ⚠️ |
| Accuracy | **96.5%** | 78.3% | **-18.2%** ⚠️ |
| MAE | **0.04 samples** | 1.15 samples | **+1.11** ⚠️ |
| Time | ~166 ms | 145.7 ms | -20 ms |

### Random Phase Gain Mode

| Metric | Old | New | Δ |
|--------|-----|-----|---|
| Hit rate | **98.0%** | 69.5% | **-28.5%** ⚠️ |
| Accuracy | **95.5%** | 77.2% | **-18.3%** ⚠️ |
| MAE | **0.11 samples** | 1.43 samples | **+1.31** ⚠️ |
| Time | ~166 ms | 146.6 ms | -20 ms |

## Key Findings

### **CRITICAL: Severe Performance Degradation** ⚠️

1. **Hit Rate Collapse:** **~28% absolute decrease** (99% → 71%)
   - Only 7 out of 10 samples now achieve exact delay lock
   - Previously 98-99% achieved perfect synchronization

2. **Accuracy Drop:** **~18% absolute decrease** (95-96% → 77-78%)
   - Nearly 1 in 5 symbols now decoded incorrectly
   - This is **below acceptable performance for practical deployment**

3. **MAE Increase:** **+1.1-1.3 samples** (0.04-0.11 → 1.15-1.43)
   - Delay estimation error increased by **10-30×**
   - Most samples now have 1-2 sample delay errors

### Minor Speed Improvement

- **~20 ms faster per sample** (12% speedup)
- This suggests code changes prioritized speed over accuracy
- **Trade-off is NOT acceptable** given the magnitude of accuracy loss

## Possible Explanations

### 1. Algorithm Changes Between December 4 and Current Version

The old test set was generated with a different version of the code. Despite no obvious changes to `solver/candidate_search.py` after December 4, the performance difference suggests:

- **Numerical differences** in underlying optimization routines
- **Changes to default parameters** that cascade through the algorithm
- **Dependency updates** (NumPy, SciPy) affecting convergence behavior

### 2. Random Phase Rotation Implementation

The random phase rotation method (rotating signal only, not noise) was verified to match the generation script. However, the **10% hit rate drop** in random_phase mode suggests:

- The rotation makes the problem significantly harder for the current algorithm
- The old algorithm may have had better phase-invariance properties

### 3. Alpha_TV Parameter Sensitivity

The old test set metadata shows `beta=4.3`, which corresponds to `alpha_tv=4.3` in current code. However, TAES_FINAL_PRESET uses `alpha_tv=6.0`. This was tested:

- `alpha_tv=6.0` (current): 77.2% accuracy (random_phase)
- `alpha_tv=4.3` (old): ~66% accuracy in spot checks

This suggests the old test set did NOT use `alpha_tv=4.3`, contradicting the metadata.

## Recommendations

### ⚠️ **CRITICAL ACTION REQUIRED**

Given the **18-28% performance degradation**, accepting the new baseline is **NOT recommended** without investigation.

### Option 1: Git Bisect to Find Regression (STRONGLY RECOMMENDED)

**Action steps:**
1. Use `git bisect` to identify the exact commit that caused the regression
2. The search range is December 4, 2024 (old test set generation) to December 1, 2024 (now)
3. Test criterion: accuracy on seed 1001000 (should be 96.9% old vs 69.5% new)
4. Once found, analyze the change and either:
   - Revert if it was an unintentional bug
   - Fix if it introduced a correctness issue
   - Document if it was an intentional trade-off

**Estimated time:** 2-3 hours
**Expected outcome:** Identify root cause and potentially recover lost performance

### Option 2: Accept New Baseline (NOT RECOMMENDED)

- **Accept 77-78% accuracy** as current performance
- Update manuscript to reflect lower performance
- **Major risk:** Performance may now be **below reviewer expectations**

**Cons:**
- 77% at SNR=-2 dB may not be competitive
- 18% performance loss without explanation looks bad
- May require re-doing all experimental results

### Option 3: Investigate Specific Hypotheses

Before bisecting, check these likely culprits:

1. **Check `alpha_tv` parameter sensitivity**
   - Run test with `alpha_tv=4.3` (old metadata value)
   - Already tested: gave ~66%, so NOT the cause

2. **Check dependency versions**
   - NumPy/SciPy updates can affect numerical convergence
   - Check `requirements.txt` or `pyproject.toml` history

3. **Check TAES_FINAL_PRESET history**
   - Was this preset modified between Dec 4 and now?
   - Specifically: `delay_method`, `candidate_score`, `top_k`

4. **Check if generation script used different solver**
   - Old script may have called a different solver function
   - Or used different default parameters

## Conclusion

The new locked test set reveals a **catastrophic 18-28% performance regression** compared to the old baseline from December 4, 2024.

**Current performance:**
- 77-78% symbol accuracy at SNR=-2 dB
- 69-71% exact delay lock rate
- 1.1-1.4 sample average delay error

**Old performance (December 4):**
- 95-96% symbol accuracy at SNR=-2 dB  
- 98-99% exact delay lock rate
- 0.04-0.11 sample average delay error

This is **NOT an acceptable baseline** for publication. The magnitude suggests a **bug or unintended algorithmic change**, not a deliberate trade-off.

**Immediate action required:** Git bisect to identify the regression commit.

**Do NOT proceed with manuscript revisions** until the root cause is identified and addressed.

## Next Steps

1. **Run git bisect** (December 4, 2024 → December 1, 2024)
2. **Test script:** Use seed 1001000 as quick test (should show 96.9% → 69.5% transition)
3. **Analyze the commit** that caused the change
4. **Decision point:** Revert, fix, or document the trade-off
5. **Re-run locked test set** with corrected code
6. **Update manuscript** only after verification

## Files Generated

- `layer2_positive_real_snr-02.json`: Full 200-sample results (positive_real mode)
- `layer2_random_phase_snr-02.json`: Full 200-sample results (random_phase mode)
- `layer2_campaign_summary.json`: Summary statistics
- `COMPARISON_REPORT.md`: This report

---

*Report generated: 2024-12-01*
*TAES_FINAL_PRESET configuration as of this date*
