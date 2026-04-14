"""
RVOL Classifier Window Sweep — Layer 2A Isolation Experiment
=============================================================
Tests how the RVOL window used ONLY as the regime classifier in Layer 2A
affects CV performance, while keeping the predictor feature matrix (X)
unchanged at the original window=20.

Usage:
    python experiments/rvol_classifier_sweep.py

Output:
    experiments/rvol_classifier_results.csv
"""

import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

sys.path.insert(0, '.')
from model.K2E_Model_V2 import (
    load_clean, engineer_features, make_X_y,
    get_cv_folds, direction_accuracy, _vol_state, ALPHAS,
)

# ── Config ───────────────────────────────────────────────────────────────────

WINDOWS  = list(range(5, 181))
MARKETS  = ['TTF', 'POWER', 'EUA']
HORIZONS = [1, 3, 5]
DATA_PATH = 'data/k2_clean.csv'
OUT_PATH  = 'experiments/rvol_classifier_results.csv'


# ── Modified cv_layer2a ───────────────────────────────────────────────────────

def cv_layer2a_sweep(X, y, rvol_classifier, n_folds=5):
    """
    Identical to cv_layer2a, except the regime classifier series is passed
    in explicitly rather than read from d by name.

    X is unchanged — RVOL20 as a predictor feature remains at window=20.
    Only the binary hi/lo regime split uses rvol_classifier.
    """
    n = len(X)
    folds = get_cv_folds(n, n_folds)
    all_pred, all_true = [], []

    for ts, te in folds:
        vol_state, _ = _vol_state(rvol_classifier, X.index, ts)
        vs_train = vol_state[:ts]
        vs_test  = vol_state[ts:te]

        Xtr, ytr = X.iloc[:ts], y.iloc[:ts]
        Xte, yte = X.iloc[ts:te], y.iloc[ts:te]

        mask_lo = vs_train == 0
        mask_hi = vs_train == 1

        # Fall back to pooled Ridge if either regime has too few observations
        min_obs = 50
        if mask_lo.sum() < min_obs or mask_hi.sum() < min_obs:
            sc = StandardScaler()
            p = Ridge(alpha=10.0).fit(
                sc.fit_transform(Xtr), ytr
            ).predict(sc.transform(Xte))
        else:
            def _tune_state(X_st, y_st):
                n_st = len(X_st)
                if n_st < 100:
                    return 10.0
                inner_folds = get_cv_folds(n_st, 3)
                best, best_a = np.inf, 10.0
                for a in ALPHAS:
                    scores = []
                    for its, ite in inner_folds:
                        sc = StandardScaler()
                        pr = Ridge(alpha=a).fit(
                            sc.fit_transform(X_st[:its]), y_st[:its]
                        ).predict(sc.transform(X_st[its:ite]))
                        scores.append(mean_squared_error(y_st[its:ite], pr) ** 0.5)
                    avg = np.mean(scores)
                    if avg < best:
                        best, best_a = avg, a
                return best_a

            a_lo = _tune_state(Xtr.values[mask_lo], ytr.values[mask_lo])
            a_hi = _tune_state(Xtr.values[mask_hi], ytr.values[mask_hi])

            sc_lo = StandardScaler().fit(Xtr.values[mask_lo])
            sc_hi = StandardScaler().fit(Xtr.values[mask_hi])
            m_lo  = Ridge(alpha=a_lo).fit(sc_lo.transform(Xtr.values[mask_lo]), ytr.values[mask_lo])
            m_hi  = Ridge(alpha=a_hi).fit(sc_hi.transform(Xtr.values[mask_hi]), ytr.values[mask_hi])

            p = np.zeros(te - ts)
            for i in range(te - ts):
                xi = Xte.values[i:i+1]
                p[i] = (m_lo.predict(sc_lo.transform(xi))[0] if vs_test[i] == 0
                        else m_hi.predict(sc_hi.transform(xi))[0])

        all_pred.extend(p)
        all_true.extend(yte.values)

    all_pred, all_true = np.array(all_pred), np.array(all_true)
    return {
        'cv_rmse': mean_squared_error(all_true, all_pred) ** 0.5,
        'cv_da':   direction_accuracy(all_true, all_pred),
    }


# ── Run sweep ────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print(f"Loading data from {DATA_PATH} ...")
    d = engineer_features(load_clean(DATA_PATH))

    records = []
    total = len(WINDOWS) * len(MARKETS) * len(HORIZONS)
    done  = 0

    for w in WINDOWS:
        for m in MARKETS:
            # Classifier series recomputed at window w — never written to d
            rvol_classifier = d[f'LR_{m}'].rolling(w).std()

            for h in HORIZONS:
                # X always built from d, so RVOL20_{market} predictor = window 20
                X, y = make_X_y(d, m, h)
                res  = cv_layer2a_sweep(X, y, rvol_classifier)

                records.append({
                    'classifier_window': w,
                    'market':  m,
                    'horizon': h,
                    'cv_rmse': round(res['cv_rmse'], 6),
                    'cv_da':   round(res['cv_da'],   3),
                })
                done += 1
                print(f"[{done:>2}/{total}]  w={w:2d}  {m}  h={h}"
                      f"  RMSE={res['cv_rmse']:.5f}  DA={res['cv_da']:.2f}%")

    results = pd.DataFrame(records)
    results.to_csv(OUT_PATH, index=False)
    print(f"\nResults saved to {OUT_PATH}")
    print("\n── Summary (mean across horizons) ──")
    print(results.groupby(['classifier_window', 'market'])[['cv_rmse', 'cv_da']].mean().round(5))
