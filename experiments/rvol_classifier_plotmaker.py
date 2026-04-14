import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('experiments/rvol_classifier_results.csv')

# Plot 1 — RMSE vs window (one line per market, one chart per horizon)
plt.figure(figsize=(15, 4))
for market in df['market'].unique():
    plt.plot(df[df['market'] == market]['classifier_window'], df[df['market'] == market]['cv_rmse'], label=market)
plt.axvline(20, color='gray', linestyle='--', linewidth=0.8, label='Baseline (w=20)')
plt.title('RMSE vs RVOL Classifier Window')
plt.xlabel('Classifier window (days)')
plt.ylabel('CV RMSE')
plt.legend()
plt.savefig('experiments/plots/plot_rmse_vs_window.png', dpi=150)


fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)

horizons = [1, 3, 5]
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
plt.savefig('experiments/plots/plot_da_vs_window.png', dpi=150)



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
plt.savefig('experiments/plots/plot_heatmap_rmse.png', dpi=150)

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
plt.savefig('experiments/plots/plot_delta_rmse.png', dpi=150)
plt.show()