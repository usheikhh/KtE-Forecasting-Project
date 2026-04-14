# RVOL Classifier Window Sweep — Experiment Guide

## What this experiment is testing

Layer 2A of the K2E model splits training data into **high-volatility** and **low-volatility** regimes, then fits a separate Ridge regression model for each. The split is determined by a single signal: the 20-day realized volatility (`RVOL20`) of the market being forecast. If yesterday's RVOL20 is above the 75th percentile of historical RVOL20 values, the model routes the prediction through the "high-vol" Ridge; otherwise through the "low-vol" Ridge.

The question this experiment answers: **does the choice of 20 days matter?**

A shorter window (e.g., 5 days) makes the regime signal reactive — it responds quickly to sudden volatility spikes but may flip regimes too frequently. A longer window (e.g., 90 days) makes the signal sluggish — regimes are stable and persistent but slow to update when market conditions change. Somewhere in between may produce a more accurate classifier, leading to better out-of-sample predictions.

**Critically, this experiment isolates the classifier role only.** The feature matrix `X` — which includes `RVOL20` as a predictor variable — is held fixed at window=20 throughout. Only the series used to decide "which model do we route this prediction through?" is varied. This means any change in results is attributable purely to the quality of the regime classifier, not to a change in the predictor features.

---

## What the results file shows

`experiments/rvol_classifier_results.csv` contains one row per combination of:

- Classifier window (5 to 180, every integer)
- Market (TTF, POWER, EUA)
- Forecast horizon (h = 1, 3, 5 trading days)

That is 176 × 3 × 3 = **1,584 rows**.

Each row reports how well Layer 2A performed under walk-forward cross-validation when that window was used as the regime classifier.

---

## Column definitions

### `classifier_window`

The rolling window (in trading days) used to compute the realized volatility series that drives the regime split.

- Window = 5 → RVOL is the standard deviation of the last 5 days of log-returns
- Window = 20 → baseline (original model setting)
- Window = 90 → approximately one calendar quarter of trading days

**Example values:** 5, 6, 7, ..., 180

---

### `market`

Which energy market is being forecast.


| Value   | Market                                     |
| ------- | ------------------------------------------ |
| `TTF`   | Dutch TTF Natural Gas (Month-1 futures)    |
| `POWER` | German Day-ahead Power                     |
| `EUA`   | EU Emissions Allowances (Cal-year futures) |


---

### `horizon`

How many trading days ahead the model is forecasting. The target variable `y` is the cumulative log-return over the next `h` days.


| Value | Meaning                                                     |
| ----- | ----------------------------------------------------------- |
| `1`   | Forecast tomorrow's return                                  |
| `3`   | Forecast the cumulative return over the next 3 trading days |
| `5`   | Forecast the cumulative return over the next 5 trading days |


Longer horizons are generally harder to forecast accurately (lower directional accuracy, higher RMSE).

---

### `cv_rmse`

**Cross-validated Root Mean Squared Error** on log-returns, computed using 5-fold walk-forward expanding-window cross-validation.

This is the primary accuracy metric. Lower is better.

Log-returns are dimensionless (e.g., a 1% move = log-return ≈ 0.01), so RMSE values are small numbers.

**Example values and interpretation:**


| `cv_rmse` | Interpretation                                          |
| --------- | ------------------------------------------------------- |
| `0.02100` | Baseline — original window=20 performance               |
| `0.02050` | 2.4% improvement over baseline — meaningful             |
| `0.02200` | 4.8% worse than baseline — this window hurts            |
| `0.01900` | Strong improvement — regime signal is better calibrated |


To compute the improvement over baseline:

```
improvement (%) = (baseline_rmse - window_rmse) / baseline_rmse × 100
```

---

### `cv_da`

**Directional Accuracy (%)** — the percentage of forecasts where the predicted sign (up or down) matches the actual sign of the return.

- 50% = random chance (coin flip)
- > 50% = better than random
- < 50% = worse than random (not necessarily bad — may reflect regime confusion)

**Example values and interpretation:**


| `cv_da` | Interpretation                                               |
| ------- | ------------------------------------------------------------ |
| `50.00` | No directional skill — same as a coin flip                   |
| `52.50` | Modest but potentially actionable edge                       |
| `54.00` | Strong directional signal for this market/horizon            |
| `48.00` | Regime classifier is actively hurting directional prediction |


Directional accuracy is particularly relevant for trading applications. Even a model with higher RMSE can be valuable if its directional accuracy is higher, since the direction of the move matters more than its exact magnitude in many strategies.

Note: RMSE and directional accuracy can move in opposite directions. A window may reduce RMSE (better magnitude estimates) while also reducing directional accuracy (worse sign prediction), or vice versa. Both should be examined together.

---

## How to identify the baseline

Filter to `classifier_window == 20` — this is the original Layer 2A performance. Every other row should be compared against this.

```python
import pandas as pd

df = pd.read_csv('experiments/rvol_classifier_results.csv')
baseline = df[df['classifier_window'] == 20].set_index(['market', 'horizon'])
```

---

## Plotting guide

### Plot 1 — RMSE vs window (one line per market, one chart per horizon)

**What it shows:** The overall shape of the relationship between window length and forecast accuracy. Look for a minimum (optimal window), flat regions (robustness), and whether the original window=20 sits near the optimum.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
horizons = [1, 3, 5]

for ax, h in zip(axes, horizons):
    for market in ['TTF', 'POWER', 'EUA']:
        sub = df[(df['horizon'] == h) & (df['market'] == market)]
        ax.plot(sub['classifier_window'], sub['cv_rmse'], label=market)
    ax.axvline(20, color='gray', linestyle='--', linewidth=0.8, label='Baseline (w=20)')
    ax.set_title(f'h = {h}')
    ax.set_xlabel('Classifier window (days)')
    ax.set_ylabel('CV RMSE')
    ax.legend()

plt.suptitle('RMSE vs RVOL Classifier Window')
plt.tight_layout()
plt.savefig('experiments/plot_rmse_vs_window.png', dpi=150)
plt.show()
```

---

### Plot 2 — Directional accuracy vs window

**What it shows:** Same structure as Plot 1 but for directional accuracy. Helps identify windows where the regime classifier produces better-calibrated high/low-vol splits, yielding more correct sign predictions.

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)

for ax, h in zip(axes, horizons):
    for market in ['TTF', 'POWER', 'EUA']:
        sub = df[(df['horizon'] == h) & (df['market'] == market)]
        ax.plot(sub['classifier_window'], sub['cv_da'], label=market)
    ax.axvline(20, color='gray', linestyle='--', linewidth=0.8, label='Baseline (w=20)')
    ax.axhline(50, color='red', linestyle=':', linewidth=0.8, label='Random (50%)')
    ax.set_title(f'h = {h}')
    ax.set_xlabel('Classifier window (days)')
    ax.set_ylabel('Directional accuracy (%)')
    ax.legend()

plt.suptitle('Directional Accuracy vs RVOL Classifier Window')
plt.tight_layout()
plt.savefig('experiments/plot_da_vs_window.png', dpi=150)
plt.show()
```

---

### Plot 3 — Heatmap: window × horizon, one chart per market

**What it shows:** Whether the optimal window is consistent across horizons, or whether short horizons prefer short windows and long horizons prefer long windows.

```python
import seaborn as sns

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for ax, market in zip(axes, ['TTF', 'POWER', 'EUA']):
    pivot = df[df['market'] == market].pivot(
        index='classifier_window', columns='horizon', values='cv_rmse'
    )
    sns.heatmap(pivot, ax=ax, cmap='RdYlGn_r', cbar_kws={'label': 'CV RMSE'})
    ax.set_title(f'{market}')
    ax.set_xlabel('Horizon (days)')
    ax.set_ylabel('Classifier window')

plt.suptitle('RMSE Heatmap: Classifier Window × Horizon')
plt.tight_layout()
plt.savefig('experiments/plot_heatmap_rmse.png', dpi=150)
plt.show()
```

---

### Plot 4 — Improvement over baseline (delta RMSE)

**What it shows:** Directly visualizes which windows beat the original window=20 and by how much. Negative delta = improvement. Makes it easier to spot the best windows without mentally comparing absolute RMSE values.

```python
baseline_rmse = df[df['classifier_window'] == 20][['market', 'horizon', 'cv_rmse']].rename(
    columns={'cv_rmse': 'baseline_rmse'}
)
df2 = df.merge(baseline_rmse, on=['market', 'horizon'])
df2['delta_rmse'] = df2['cv_rmse'] - df2['baseline_rmse']

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)

for ax, h in zip(axes, horizons):
    for market in ['TTF', 'POWER', 'EUA']:
        sub = df2[(df2['horizon'] == h) & (df2['market'] == market)]
        ax.plot(sub['classifier_window'], sub['delta_rmse'], label=market)
    ax.axvline(20, color='gray', linestyle='--', linewidth=0.8)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_title(f'h = {h}')
    ax.set_xlabel('Classifier window (days)')
    ax.set_ylabel('RMSE delta vs baseline (lower = better)')
    ax.legend()

plt.suptitle('RMSE Improvement Over Baseline (window=20)')
plt.tight_layout()
plt.savefig('experiments/plot_delta_rmse.png', dpi=150)
plt.show()
```

---

## What patterns to look for


| Pattern                                       | What it means                                                                                      |
| --------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| U-shaped RMSE curve with minimum away from 20 | A different window is a better regime classifier; worth updating the model                         |
| Flat curve across windows                     | The model is insensitive to classifier window — regime switching may not be adding much value      |
| Monotonically decreasing RMSE as window grows | Longer, more stable regimes work better — the market has persistent volatility states              |
| Monotonically increasing RMSE as window grows | Short reactive windows work better — the market cycles through vol regimes quickly                 |
| Different optima per market                   | Each market has a different volatility persistence structure — per-market windows may be warranted |
| RMSE improves but directional accuracy falls  | The window improves magnitude estimation but confuses regime routing — trade-off to consider       |
| Minimum near original window=20               | Original choice was well-calibrated; no change needed                                              |


