# RVOL Classifier Window Sweep — Findings

## What was tested

Layer 2A splits training data into high/low volatility regimes using a realized volatility threshold, then fits a separate Ridge model per regime. The original model uses a 20-day RVOL window as the regime classifier.

This experiment asked: **does the 20-day window matter, and is there a better one?**

We swept classifier windows from 5 to 180 days across all 3 markets and all 3 horizons (1,584 combinations). Crucially, the predictor feature matrix X was held fixed throughout — RVOL20 as a predictor variable remained at window=20. Only the series used to decide *which sub-model routes the prediction* was varied. Any change in results is attributable purely to the quality of the regime classifier.

---

## Best RMSE by market and horizon

| Market | Horizon | Best window | RMSE improvement vs baseline |
|--------|---------|-------------|------------------------------|
| TTF | h=1 | 82 | +2.0% |
| TTF | h=3 | 87 | +3.5% |
| TTF | h=5 | 88 | +3.9% |
| POWER | h=1 | 118 | +6.1% |
| POWER | h=3 | 84 | +3.2% |
| POWER | h=5 | 83 | +5.3% |
| EUA | h=1 | 35 | +0.6% |
| EUA | h=3 | 55 | +1.8% |
| EUA | h=5 | 179 | +0.8% |

---

## Best directional accuracy by market and horizon

| Market | Horizon | Best DA | Best window | Baseline DA | Delta |
|--------|---------|---------|-------------|-------------|-------|
| TTF | h=1 | 56.3% | 136 | 52.3% | +4.0pp |
| TTF | h=3 | 56.9% | 56 | 51.4% | +5.4pp |
| TTF | h=5 | 55.2% | 83 | 50.8% | +4.4pp |
| POWER | h=1 | 51.9% | 43 | 48.9% | +3.0pp |
| POWER | h=3 | 52.2% | 7 | 49.3% | +2.9pp |
| POWER | h=5 | 50.1% | 178 | 45.8% | +4.2pp |
| EUA | h=1 | 51.3% | 5 | 50.1% | +1.2pp |
| EUA | h=3 | 50.1% | 5 | 46.5% | +3.6pp |
| EUA | h=5 | 49.9% | 11 | 49.0% | +1.0pp |

Baseline = window=20 (original model).

---

## Findings per market

### TTF — strong signal, clear recommendation

Window=20 was too short. TTF has persistent volatility regimes at the 2–4 month timescale, and the 20-day classifier was flipping regimes on noise.

- **RMSE optimum:** ~85–88 days, consistent across all horizons
- **DA optimum:** 56–136 days depending on horizon; TTF h=3 peaks at 56.9% DA at window=56
- **Practical recommendation: window=85.** Covers all three horizons well on both metrics. The 56–88 day band is broadly good — picking any value in this range is defensible.
- DA of 55–57% across all horizons is the strongest directional signal in the sweep and is supported by a wide plateau of windows (not a single outlier).

### POWER — largest RMSE gains, DA remains weak

Power benefits most from a longer classifier window in terms of RMSE (up to 6.1% improvement at h=1). This suggests the 20-day window was miscalibrated for Power's volatility structure.

- **RMSE optimum:** 83–118 days (h=3/5 converge around 83–84; h=1 wants ~118)
- **DA:** Improves over the sub-50% baseline but peaks at only 52% — Power directional accuracy is weak across the board regardless of window
- **Practical recommendation: window=85** for h=3/5; **window=110–120** for h=1 if running per-horizon windows.

### EUA — marginal and inconsistent, Layer 2A likely not adding value

- RMSE gains are small (<2%) and the h=5 optimum sits at the edge of the range (window=179), suggesting the sweep hasn't found a true minimum
- DA never exceeds 52% and h=5 cannot reach 50% at any window
- EUA volatility is driven by policy announcements and macro shocks rather than persistent cycles — no single RVOL window captures a stable regime structure
- **Recommendation: keep window=20 or consider disabling Layer 2A for EUA entirely**

---

## Summary recommendation

| Market | Recommended classifier window | Confidence |
|--------|------------------------------|------------|
| TTF | **85** | High — both RMSE and DA improve consistently across all horizons |
| POWER | **85** (h=3/5), **115** (h=1) | Medium — large RMSE gains; DA improves but stays near 50% |
| EUA | Keep 20 | Low — gains too small to justify changing |

---

## Files

| File | Description |
|------|-------------|
| `rvol_classifier_sweep.py` | Sweep script — runs 1,584 CV evaluations |
| `rvol_classifier_results.csv` | Raw results (classifier_window, market, horizon, cv_rmse, cv_da) |
| `rvol_classifier_sweep_guide.md` | Column definitions, plotting guide, interpretation patterns |
| `rvol_classifier_plotmaker.py` | Generates the four diagnostic plots |
| `plots/` | RMSE vs window, DA vs window, heatmaps, delta-RMSE charts |
