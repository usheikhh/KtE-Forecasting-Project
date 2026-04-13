"""
K2 Energy / Fordham University Collaboration
Phase 1 v3: Three-Layer Model Architecture

Layer 1: Ridge-ARX Baseline (unchanged from v2)
Layer 2: Regime-conditional Ridge-ARX
  2A — Vol-state switching: separate Ridge per high/low volatility regime
  2B — GARCH-weighted: EWMA inverse-variance weighting on observations
Layer 3: Three-state Markov-switching ARX (endogenous regime estimation)

Markets: TTF Natural Gas | German Power | EUA Emissions
Horizons: h = 1, 3, 5 trading days

Three economic regimes (discovered endogenously by Layer 3):
  State 0 — Normal: wide coal-gas buffer, moderate prices
  State 1 — Dual-stress: buffer narrow, both gas AND coal elevated
  State 2 — Gas crisis: buffer collapsed, extreme gas prices

Usage:
  python The_Goods_V3.py --train "Dataset 2021-2024_v2.xlsx"
  python The_Goods_V3.py --train "Dataset 2021-2024_v2.xlsx" --layer 2a
  python The_Goods_V3.py --train "Dataset 2021-2024_v2.xlsx" --predict Dataset_2025.xlsx
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

try:
    from arch import arch_model
    HAS_ARCH = True
except ImportError:
    HAS_ARCH = False

from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
import statsmodels.api as sm


# ═══════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════

def load_clean(path):
    ext = Path(path).suffix.lower()
    if ext == '.csv':
        df = pd.read_csv(path).copy()
    else:
        all_sheets = pd.read_excel(path, sheet_name=None)
        if 'k2_clean' in all_sheets:
            df = all_sheets['k2_clean'].copy()
        elif 'Data' in all_sheets:
            df = all_sheets['Data'].copy()
        else:
            raise KeyError(
                f"No supported sheet found in {path}. Expected 'k2_clean' or 'Data'."
            )

    df = df.rename(columns={'ID': 'Date', 'DATE': 'Date'})
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date']).sort_values('Date').reset_index(drop=True)
    for c in df.columns:
        if c not in ['Date', 'Unnamed: 0']:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    return df


# ═══════════════════════════════════════════════════════════════════════════
# 2. FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════

def engineer_features(df):
    d = df.copy()

    # ── Anomalies (actual minus seasonal baseline)
    d['TEMP_ANOM_DE']     = d['MF_TEMPERATURE_GERMANY_ACTUAL_C'] - d['MF_TEMPERATURE_NORMAL_GERMANY_NORMAL_C']
    d['TEMP_ANOM_FR']     = d['MF_TEMPERATURE_FRANCE_ACTUAL_C']  - d['MF_TEMPERATURE_NORMAL_FRANCE_NORMAL_C']
    d['GAS_CONS_ANOM_DE'] = (d['MF_GAS_CONSUMPTION_GERMANY_ACTUAL_GWH_D']
                              - d['MF_GAS_CONSUMPTION_GERMANY_AVG_2Y_GWH_D'])
    d['WATER_ANOM_SCAN']  = (d['MF_WATER_RESERVOIR_SCANDINAVIA_ACTUAL_TWH']
                              - d['MF_WATER_RESERVOIR_NORMAL_SCANDINAVIA_NORMAL_TWH'])
    d['D_GAS_CONS_ANOM']  = d['GAS_CONS_ANOM_DE'].diff()

    # ── Seasonal temperature split
    d['WARM_SEASON']    = d['Date'].dt.month.isin([4,5,6,7,8,9]).astype(float)
    d['COOL_SEASON']    = 1 - d['WARM_SEASON']
    d['TEMP_ANOM_WARM'] = d['TEMP_ANOM_DE'] * d['WARM_SEASON']
    d['TEMP_ANOM_COOL'] = d['TEMP_ANOM_DE'] * d['COOL_SEASON']

    # ── Storage level deviation from seasonal normal
    storage = d['MF_EU_STORAGE_STORAGE_ACTUAL_STORAGE_TWH']
    d['STORAGE_DOY_MEAN']  = storage.groupby(d['Date'].dt.dayofyear).transform('mean')
    d['STORAGE_DEVIATION'] = storage - d['STORAGE_DOY_MEAN']

    # ── Log-returns for all price series
    price_map = {
        'BM_TTF_M1_CLOSE_EUR_MWH':              'TTF',
        'BM_GERMANY_POWER_M1_CLOSE_EUR_MWH':    'POWER',
        'BM_EUA_CO2_CAL1_PRICE_EUR_TON':        'EUA',
        'IM_BRENT_M1_PRICE_USD_BBL':            'BRENT',
        'IM_COAL_CAL1_PRICE_USD_TON':           'COAL',
        'IM_JKM_LNG_M1_PRICE_USD_MMBTU':       'JKM',
        'IM_SPOT_GAS_TTF_DA_PRICE_EUR_MWH':    'TTF_DA',
        'IM_COAL_GAS_SWITCH_M1_SUPPORT_EUR_MWH':   'COAL_GS',
        'IM_COAL_GAS_SWITCH_CAL1_SUPPORT_EUR_MWH': 'COAL_GS_CAL',
    }
    for col, nm in price_map.items():
        d[f'LR_{nm}'] = np.log(d[col].clip(lower=0.001)).diff()

    flow_map = {
        'MF_LNG_EUROPE_FLOW_ACTUAL_FLOW_GWH_D':                    'LNG_FLOW',
        'MF_NORWAY_GAS_IMPORT_ACTUAL_VALUE_GWH_D':                 'NOR_GAS',
        'MF_POWER_LOAD_GERMANY_ACTUAL_LOAD_GW':                    'LOAD',
        'MF_RENEWABLES_GENERATION_GERMANY_WIND_GENERATION_GW':     'WIND',
        'MF_RENEWABLES_GENERATION_GERMANY_SOLAR_GENERATION_GW':    'SOLAR',
        'MF_NUCLEAR_GENERATION_FRANCE_GENERATION_GW':              'NUCLEAR_FR',
    }
    for col, nm in flow_map.items():
        d[f'LR_{nm}'] = np.log(d[col].clip(lower=0.1)).diff()

    # ── Realized volatility — 5-day and 20-day
    for nm in ['TTF', 'POWER', 'EUA']:
        d[f'RVOL20_{nm}'] = d[f'LR_{nm}'].rolling(20).std()
        d[f'RVOL5_{nm}']  = d[f'LR_{nm}'].rolling(5).std()

    # ── Asymmetric EUA pass-through
    d['LR_EUA_pos'] = d['LR_EUA'].clip(lower=0)
    d['LR_EUA_neg'] = d['LR_EUA'].clip(upper=0)

    # ── Russian pipeline
    d['RUS_PIPE']   = d['MF_RUSSIAN_PIPELINE_FLOW_ACTUAL_FLOW_GWH_D'].where(
        d['Date'] <= '2022-09-26', 0)
    d['D_RUS_PIPE'] = d['RUS_PIPE'].diff()

    # ── Coal-gas switch buffer features
    sup_m1  = 'IM_COAL_GAS_SWITCH_M1_SUPPORT_EUR_MWH'
    res_m1  = 'IM_COAL_GAS_SWITCH_M1_RESISTANCE_EUR_MWH'
    sup_cal = 'IM_COAL_GAS_SWITCH_CAL1_SUPPORT_EUR_MWH'
    res_cal = 'IM_COAL_GAS_SWITCH_CAL1_RESISTANCE_EUR_MWH'

    d['NO_BUFFER_M1']  = df[res_m1].isna().astype(float)
    d['NO_BUFFER_CAL'] = df[res_cal].isna().astype(float)

    d['LOG_BUFFER_M1']  = np.where(
        (df[res_m1] - df[sup_m1]) > 0,
        np.log((df[res_m1] - df[sup_m1]).clip(lower=0.01)), 0.0)
    d['LOG_BUFFER_CAL'] = np.where(
        (df[res_cal] - df[sup_cal]) > 0,
        np.log((df[res_cal] - df[sup_cal]).clip(lower=0.01)), 0.0)

    # ── COT — forward-fill
    cot_map = {
        'MF_COT_TTF_HEDGE_FUNDS_NET_MWH':  'COT_TTF_HF_NET',
        'MF_COT_TTF_COMMERCIAL_NET_MWH':   'COT_TTF_COMM_NET',
        'MF_COT_TTF_TOTAL_LONG_MWH':       'COT_TTF_LONG',
        'MF_COT_TTF_TOTAL_SHORT_MWH':      'COT_TTF_SHORT',
        'MF_COT_EUA_HEDGE_FUNDS_NET_TON':  'COT_EUA_HF_NET',
        'MF_COT_EUA_COMMERCIAL_NET_TON':   'COT_EUA_COMM_NET',
        'MF_COT_EUA_TOTAL_LONG_TON':       'COT_EUA_LONG',
        'MF_COT_EUA_TOTAL_SHORT_TON':      'COT_EUA_SHORT',
    }
    for raw_col, nm in cot_map.items():
        d[nm] = df[raw_col].ffill()

    d['D_COT_TTF_HF_NET']  = d['COT_TTF_HF_NET'].diff()
    d['D_COT_TTF_COMM_NET']= d['COT_TTF_COMM_NET'].diff()
    d['D_COT_EUA_HF_NET']  = d['COT_EUA_HF_NET'].diff()
    d['D_COT_EUA_COMM_NET']= d['COT_EUA_COMM_NET'].diff()

    d['COT_TTF_HF_RATIO'] = (d['COT_TTF_LONG']
                              / (d['COT_TTF_LONG'] + d['COT_TTF_SHORT']).clip(lower=1))
    d['COT_EUA_HF_RATIO'] = (d['COT_EUA_LONG']
                              / (d['COT_EUA_LONG'] + d['COT_EUA_SHORT']).clip(lower=1))

    return d


# ═══════════════════════════════════════════════════════════════════════════
# 3. FEATURE BLOCKS (identical to v2)
# ═══════════════════════════════════════════════════════════════════════════

def L(s, lag):
    return s.shift(lag)


def features_TTF(d):
    return {
        'LR_TTF_lag1': L(d['LR_TTF'], 1), 'LR_TTF_lag2': L(d['LR_TTF'], 2),
        'LR_TTF_lag3': L(d['LR_TTF'], 3), 'LR_TTF_lag5': L(d['LR_TTF'], 5),
        'LR_POWER_lag1':  L(d['LR_POWER'],  1),
        'LR_TTF_DA_lag1': L(d['LR_TTF_DA'], 1),
        'LR_COAL_lag1':   L(d['LR_COAL'],   1),
        'LR_BRENT_lag1':  L(d['LR_BRENT'],  1),
        'LR_JKM_lag1':    L(d['LR_JKM'],    1),
        'D_GAS_CONS_ANOM':  L(d['D_GAS_CONS_ANOM'],    1),
        'TEMP_ANOM_WARM':   L(d['TEMP_ANOM_WARM'],      1),
        'TEMP_ANOM_COOL':   L(d['TEMP_ANOM_COOL'],      1),
        'STORAGE_DEV':      L(d['STORAGE_DEVIATION'],   1),
        'LR_LNG_FLOW': L(d['LR_LNG_FLOW'], 1),
        'LR_NOR_GAS':  L(d['LR_NOR_GAS'],  1),
        'D_RUS_PIPE':  L(d['D_RUS_PIPE'],  1),
        'NO_BUFFER_M1':    d['NO_BUFFER_M1'],
        'LOG_BUFFER_M1':   L(d['LOG_BUFFER_M1'],  1),
        'RVOL20_TTF':      L(d['RVOL20_TTF'],     1),
        'RVOL5_TTF':       L(d['RVOL5_TTF'],      1),
        'LR_JKM_x_NOBUF':  L(d['LR_JKM'],  1) * d['NO_BUFFER_M1'],
        'LR_COAL_x_NOBUF': L(d['LR_COAL'], 1) * d['NO_BUFFER_M1'],
        'D_COT_TTF_HF_NET': L(d['D_COT_TTF_HF_NET'],  1),
        'COT_TTF_HF_RATIO': L(d['COT_TTF_HF_RATIO'],  1),
    }


def features_POWER(d):
    return {
        'LR_POWER_lag1': L(d['LR_POWER'], 1), 'LR_POWER_lag2': L(d['LR_POWER'], 2),
        'LR_POWER_lag3': L(d['LR_POWER'], 3), 'LR_POWER_lag5': L(d['LR_POWER'], 5),
        'LR_TTF_lag1':  L(d['LR_TTF'],     1),
        'LR_EUA_pos':   L(d['LR_EUA_pos'], 1),
        'LR_EUA_neg':   L(d['LR_EUA_neg'], 1),
        'LR_COAL_lag1': L(d['LR_COAL'],    1),
        'LR_LOAD':        L(d['LR_LOAD'],        1),
        'TEMP_ANOM_WARM': L(d['TEMP_ANOM_WARM'], 1),
        'TEMP_ANOM_COOL': L(d['TEMP_ANOM_COOL'], 1),
        'LR_WIND':       L(d['LR_WIND'],       1),
        'LR_SOLAR':      L(d['LR_SOLAR'],      1),
        'LR_NUCLEAR_FR': L(d['LR_NUCLEAR_FR'], 1),
        'WATER_ANOM_SCAN': L(d['WATER_ANOM_SCAN'], 1),
        'NO_BUFFER_M1':    d['NO_BUFFER_M1'],
        'RVOL20_POWER':    L(d['RVOL20_POWER'], 1),
        'RVOL5_POWER':     L(d['RVOL5_POWER'],  1),
        'LR_TTF_x_NOBUF':  L(d['LR_TTF'],      1) * d['NO_BUFFER_M1'],
        'LR_EUA_x_NOBUF':  L(d['LR_EUA_pos'],  1) * d['NO_BUFFER_M1'],
    }


def features_EUA(d):
    return {
        'LR_EUA_lag1': L(d['LR_EUA'], 1), 'LR_EUA_lag2': L(d['LR_EUA'], 2),
        'LR_EUA_lag3': L(d['LR_EUA'], 3), 'LR_EUA_lag5': L(d['LR_EUA'], 5),
        'LR_COAL_GS':     L(d['LR_COAL_GS'],     1),
        'LR_COAL_GS_CAL': L(d['LR_COAL_GS_CAL'], 1),
        'LR_BRENT_lag1':  L(d['LR_BRENT'],        1),
        'LR_TTF_lag1':    L(d['LR_TTF'],          1),
        'LR_COAL_lag1':   L(d['LR_COAL'],         1),
        'LR_POWER_lag1':  L(d['LR_POWER'],        1),
        'TEMP_ANOM_COOL': L(d['TEMP_ANOM_COOL'], 1),
        'LR_LOAD':        L(d['LR_LOAD'],        1),
        'D_RUS_PIPE':  L(d['D_RUS_PIPE'],  1),
        'LR_LNG_FLOW': L(d['LR_LNG_FLOW'], 1),
        'NO_BUFFER_M1':    d['NO_BUFFER_M1'],
        'NO_BUFFER_CAL':   d['NO_BUFFER_CAL'],
        'LOG_BUFFER_CAL':  L(d['LOG_BUFFER_CAL'], 1),
        'RVOL20_EUA':      L(d['RVOL20_EUA'],     1),
        'RVOL5_EUA':       L(d['RVOL5_EUA'],      1),
        'RVOL20_TTF':      L(d['RVOL20_TTF'],     1),
        'LR_COAL_x_NOBUF': L(d['LR_COAL'],        1) * d['NO_BUFFER_M1'],
        'D_COT_EUA_HF_NET': L(d['D_COT_EUA_HF_NET'],  1),
        'COT_EUA_HF_RATIO': L(d['COT_EUA_HF_RATIO'],  1),
    }


FEAT_FNS  = {'TTF': features_TTF, 'POWER': features_POWER, 'EUA': features_EUA}
TARGET_LR = {'TTF': 'LR_TTF', 'POWER': 'LR_POWER', 'EUA': 'LR_EUA'}
TARGET_P  = {
    'TTF':   'BM_TTF_M1_CLOSE_EUR_MWH',
    'POWER': 'BM_GERMANY_POWER_M1_CLOSE_EUR_MWH',
    'EUA':   'BM_EUA_CO2_CAL1_PRICE_EUR_TON',
}


# ═══════════════════════════════════════════════════════════════════════════
# 4. DATASET CONSTRUCTION & SHARED UTILITIES
# ═══════════════════════════════════════════════════════════════════════════

def make_X_y(d, market, h):
    feats = FEAT_FNS[market](d)
    X = pd.DataFrame(feats, index=d.index)
    lr = d[TARGET_LR[market]]
    y = lr.shift(-1).rolling(h).sum().shift(-(h - 1))
    combined = pd.concat([X, y.rename('y')], axis=1).dropna()
    return combined.iloc[:, :-1], combined['y']


def get_cv_folds(n, n_folds=5):
    """Expanding-window fold boundaries. Returns list of (train_end, test_end)."""
    fold = n // (n_folds + 1)
    folds = []
    for f in range(n_folds):
        ts = fold + f * fold
        te = ts + fold
        if te > n:
            break
        folds.append((ts, te))
    return folds


def direction_accuracy(y_true, y_pred):
    return (np.sign(y_pred) == np.sign(np.asarray(y_true))).mean() * 100


ALPHAS = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


# ═══════════════════════════════════════════════════════════════════════════
# 5. LAYER 1 — RIDGE-ARX BASELINE
# ═══════════════════════════════════════════════════════════════════════════

def tune_alpha_l1(X, y, n_folds=5):
    """Walk-forward alpha selection for standard Ridge."""
    n = len(X)
    folds = get_cv_folds(n, n_folds)
    alpha_scores = {a: [] for a in ALPHAS}
    for ts, te in folds:
        sc = StandardScaler()
        Xtr = sc.fit_transform(X.iloc[:ts])
        Xte = sc.transform(X.iloc[ts:te])
        ytr, yte = y.iloc[:ts], y.iloc[ts:te]
        for a in ALPHAS:
            p = Ridge(alpha=a).fit(Xtr, ytr).predict(Xte)
            alpha_scores[a].append(mean_squared_error(yte, p) ** 0.5)
    return min(ALPHAS, key=lambda a: np.mean(alpha_scores[a]))


def cv_layer1(X, y, alpha, n_folds=5):
    """Walk-forward CV diagnostics for Layer 1."""
    n = len(X)
    folds = get_cv_folds(n, n_folds)
    all_pred, all_true = [], []
    for ts, te in folds:
        sc = StandardScaler()
        Xtr = sc.fit_transform(X.iloc[:ts])
        Xte = sc.transform(X.iloc[ts:te])
        ytr, yte = y.iloc[:ts], y.iloc[ts:te]
        p = Ridge(alpha=alpha).fit(Xtr, ytr).predict(Xte)
        all_pred.extend(p)
        all_true.extend(yte.values)
    all_pred, all_true = np.array(all_pred), np.array(all_true)
    return {
        'cv_rmse': mean_squared_error(all_true, all_pred) ** 0.5,
        'cv_da':   direction_accuracy(all_true, all_pred),
        'naive_rmse': mean_squared_error(all_true, np.zeros_like(all_true)) ** 0.5,
    }


def fit_layer1(d, market, h):
    """Full Layer 1 pipeline: tune alpha, CV, fit final model."""
    X, y = make_X_y(d, market, h)
    alpha = tune_alpha_l1(X, y)
    cv = cv_layer1(X, y, alpha)
    sc = StandardScaler()
    model = Ridge(alpha=alpha).fit(sc.fit_transform(X), y)
    return {
        'model': model, 'scaler': sc, 'alpha': alpha,
        'feature_names': X.columns.tolist(),
        'cv': cv, 'n_train': len(X), 'X': X, 'y': y,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 6. LAYER 2A — VOL-STATE SWITCHING RIDGE
# ═══════════════════════════════════════════════════════════════════════════
#
# Motivation: Byun & Cho (2013), Lutz et al. (2013) show that high- and
# low-volatility periods are distinct data-generating processes.
# We train separate Ridge models per vol regime and switch at forecast time.

def _vol_state(rvol_series, index, train_end):
    """Classify into high/low vol using expanding 75th percentile on training data."""
    rvol = rvol_series.reindex(index)
    threshold = rvol.iloc[:train_end].quantile(0.75)
    return (rvol > threshold).astype(int).values, threshold


def cv_layer2a(X, y, d, market, n_folds=5):
    """Walk-forward CV for vol-state switching Ridge."""
    n = len(X)
    folds = get_cv_folds(n, n_folds)
    rvol_col = f'RVOL20_{market}'
    rvol_series = d[rvol_col]
    all_pred, all_true = [], []

    for ts, te in folds:
        vol_state, thr = _vol_state(rvol_series, X.index, ts)
        vs_train = vol_state[:ts]
        vs_test  = vol_state[ts:te]

        Xtr, ytr = X.iloc[:ts], y.iloc[:ts]
        Xte, yte = X.iloc[ts:te], y.iloc[ts:te]

        mask_lo = vs_train == 0
        mask_hi = vs_train == 1

        # Need minimum observations per state; fall back to pooled if too few
        min_obs = 50
        if mask_lo.sum() < min_obs or mask_hi.sum() < min_obs:
            sc = StandardScaler()
            p = Ridge(alpha=10.0).fit(sc.fit_transform(Xtr), ytr).predict(
                sc.transform(Xte))
        else:
            # Tune alpha per state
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
                        xtr = sc.fit_transform(X_st[:its])
                        xte = sc.transform(X_st[its:ite])
                        pr = Ridge(alpha=a).fit(xtr, y_st[:its]).predict(xte)
                        scores.append(mean_squared_error(y_st[its:ite], pr) ** 0.5)
                    avg = np.mean(scores)
                    if avg < best:
                        best, best_a = avg, a
                return best_a

            a_lo = _tune_state(Xtr.values[mask_lo], ytr.values[mask_lo])
            a_hi = _tune_state(Xtr.values[mask_hi], ytr.values[mask_hi])

            sc_lo = StandardScaler().fit(Xtr.values[mask_lo])
            sc_hi = StandardScaler().fit(Xtr.values[mask_hi])

            m_lo = Ridge(alpha=a_lo).fit(sc_lo.transform(Xtr.values[mask_lo]),
                                         ytr.values[mask_lo])
            m_hi = Ridge(alpha=a_hi).fit(sc_hi.transform(Xtr.values[mask_hi]),
                                         ytr.values[mask_hi])

            p = np.zeros(te - ts)
            for i in range(te - ts):
                xi = Xte.values[i:i+1]
                if vs_test[i] == 0:
                    p[i] = m_lo.predict(sc_lo.transform(xi))[0]
                else:
                    p[i] = m_hi.predict(sc_hi.transform(xi))[0]

        all_pred.extend(p)
        all_true.extend(yte.values)

    all_pred, all_true = np.array(all_pred), np.array(all_true)
    return {
        'cv_rmse': mean_squared_error(all_true, all_pred) ** 0.5,
        'cv_da':   direction_accuracy(all_true, all_pred),
    }


def fit_layer2a(d, market, h):
    """Fit final Layer 2A model on full training data."""
    X, y = make_X_y(d, market, h)
    rvol_col = f'RVOL20_{market}'
    rvol = d[rvol_col].reindex(X.index)
    threshold = rvol.quantile(0.75)
    vs = (rvol > threshold).astype(int).values
    mask_lo, mask_hi = vs == 0, vs == 1

    sc_lo = StandardScaler().fit(X.values[mask_lo])
    sc_hi = StandardScaler().fit(X.values[mask_hi])

    a_lo = tune_alpha_l1(
        pd.DataFrame(X.values[mask_lo], columns=X.columns),
        pd.Series(y.values[mask_lo]), n_folds=3)
    a_hi = tune_alpha_l1(
        pd.DataFrame(X.values[mask_hi], columns=X.columns),
        pd.Series(y.values[mask_hi]), n_folds=3)

    m_lo = Ridge(alpha=a_lo).fit(sc_lo.transform(X.values[mask_lo]), y.values[mask_lo])
    m_hi = Ridge(alpha=a_hi).fit(sc_hi.transform(X.values[mask_hi]), y.values[mask_hi])

    cv = cv_layer2a(X, y, d, market)
    return {
        'model_lo': m_lo, 'model_hi': m_hi,
        'scaler_lo': sc_lo, 'scaler_hi': sc_hi,
        'alpha_lo': a_lo, 'alpha_hi': a_hi,
        'threshold': threshold, 'rvol_col': rvol_col,
        'feature_names': X.columns.tolist(),
        'cv': cv, 'n_lo': mask_lo.sum(), 'n_hi': mask_hi.sum(),
    }


# ═══════════════════════════════════════════════════════════════════════════
# 7. LAYER 2B — GARCH-WEIGHTED RIDGE
# ═══════════════════════════════════════════════════════════════════════════
#
# Motivation: crisis observations with extreme variance dominate OLS/Ridge
# coefficient estimates. Weighting by inverse conditional variance reduces
# crisis influence, producing coefficients more representative of the full
# sample. Uses GARCH(1,1) if `arch` is available, else EWMA(λ=0.94).

def _cond_vol(returns):
    """Estimate conditional volatility. GARCH(1,1) preferred, EWMA fallback."""
    if HAS_ARCH:
        try:
            am = arch_model(returns.dropna() * 100, vol='GARCH', p=1, q=1,
                            mean='Zero', rescale=False)
            res = am.fit(disp='off', show_warning=False)
            vol = res.conditional_volatility / 100
            return vol.reindex(returns.index).ffill().bfill()
        except Exception:
            pass
    # EWMA fallback (RiskMetrics λ=0.94)
    sq = (returns ** 2).ffill()
    ewma_var = sq.ewm(alpha=0.06, adjust=False).mean()
    return np.sqrt(ewma_var).clip(lower=1e-6)


def cv_layer2b(X, y, d, market, h, n_folds=5):
    """Walk-forward CV for GARCH-weighted Ridge."""
    n = len(X)
    folds = get_cv_folds(n, n_folds)
    lr_series = d[TARGET_LR[market]].reindex(X.index)
    all_pred, all_true = [], []

    for ts, te in folds:
        # Estimate conditional vol from training-period returns only
        vol_train = _cond_vol(lr_series.iloc[:ts])
        weights = (1.0 / vol_train).values
        weights = weights / weights.mean()  # normalize to mean=1

        sc = StandardScaler()
        Xtr = sc.fit_transform(X.iloc[:ts])
        Xte = sc.transform(X.iloc[ts:te])
        ytr, yte = y.iloc[:ts].values, y.iloc[ts:te].values

        # Tune alpha with sample weights
        best_a, best_score = 10.0, np.inf
        for a in ALPHAS:
            m = Ridge(alpha=a).fit(Xtr, ytr, sample_weight=weights)
            # Evaluate on unweighted test set
            pr = m.predict(Xte)
            score = mean_squared_error(yte, pr) ** 0.5
            if score < best_score:
                best_a, best_score = a, score

        p = Ridge(alpha=best_a).fit(Xtr, ytr, sample_weight=weights).predict(Xte)
        all_pred.extend(p)
        all_true.extend(yte)

    all_pred, all_true = np.array(all_pred), np.array(all_true)
    return {
        'cv_rmse': mean_squared_error(all_true, all_pred) ** 0.5,
        'cv_da':   direction_accuracy(all_true, all_pred),
    }


def fit_layer2b(d, market, h):
    """Fit final Layer 2B model on full training data."""
    X, y = make_X_y(d, market, h)
    lr_series = d[TARGET_LR[market]].reindex(X.index)
    vol = _cond_vol(lr_series)
    weights = (1.0 / vol).values
    weights = weights / weights.mean()

    sc = StandardScaler()
    X_scaled = sc.fit_transform(X)

    # Tune alpha
    best_a, best_score = 10.0, np.inf
    folds = get_cv_folds(len(X), 5)
    for a in ALPHAS:
        scores = []
        for ts, te in folds:
            m = Ridge(alpha=a).fit(X_scaled[:ts], y.values[:ts],
                                   sample_weight=weights[:ts])
            pr = m.predict(X_scaled[ts:te])
            scores.append(mean_squared_error(y.values[ts:te], pr) ** 0.5)
        avg = np.mean(scores)
        if avg < best_score:
            best_a, best_score = avg, a

    model = Ridge(alpha=best_a).fit(X_scaled, y.values, sample_weight=weights)
    cv = cv_layer2b(X, y, d, market, h)

    return {
        'model': model, 'scaler': sc, 'alpha': best_a,
        'feature_names': X.columns.tolist(),
        'cv': cv, 'n_train': len(X),
        'vol_method': 'GARCH(1,1)' if HAS_ARCH else 'EWMA(0.94)',
    }


# ═══════════════════════════════════════════════════════════════════════════
# 8. LAYER 3 — THREE-STATE MARKOV-SWITCHING ARX
# ═══════════════════════════════════════════════════════════════════════════
#
# Motivation: Koop & Tole (2011) and Lutz et al. (2013) show that energy
# price drivers shift across regimes. Rather than engineering regime
# thresholds (Layer 1) or pre-classifying by volatility (Layer 2A), the
# Markov-switching model discovers regime boundaries endogenously.
#
# Three states correspond to:
#   State 0 — Normal (low variance, moderate coefficients)
#   State 1 — Dual-stress (medium variance, amplified fuel interactions)
#   State 2 — Gas crisis (high variance, structural break in coefficients)
#
# To keep estimation tractable (~1000 obs), we select the top K features
# from Layer 1's Ridge coefficients.

MAX_MS_FEATURES = 5   # keep Markov-switching tractable (~1000 obs)


def _select_top_features(l1_fit, k=MAX_MS_FEATURES):
    """Pick top k features by absolute Ridge coefficient from Layer 1."""
    coefs = np.abs(l1_fit['model'].coef_)
    names = l1_fit['feature_names']
    top_idx = np.argsort(coefs)[-k:]
    return [names[i] for i in sorted(top_idx)]


def _param_lookup(res):
    """Map statsmodels parameter names to values across Series/ndarray outputs."""
    names = list(getattr(res.model, 'param_names', []) or [])
    values = np.asarray(res.params, dtype=float)
    if len(names) != len(values):
        return {}
    return dict(zip(names, values))


def _smoothed_probs_array(res):
    """Return smoothed regime probabilities as a 2D numpy array."""
    probs = np.asarray(res.smoothed_marginal_probabilities, dtype=float)
    if probs.ndim == 1:
        probs = probs.reshape(-1, 1)
    return probs


def _order_states(res, n_states):
    """Reorder states by variance (ascending) so state 0 = calmest."""
    params = _param_lookup(res)
    variances = []
    for k in range(n_states):
        variances.append(params.get(f'sigma2[{k}]', np.inf))
    if not np.isfinite(variances).any():
        return np.arange(n_states)
    order = np.argsort(variances)
    return order


def _extract_betas(res, n_states, n_coef):
    """Extract state-specific coefficient vectors from fitted result."""
    betas = np.zeros((n_states, n_coef))
    params = _param_lookup(res)
    for k in range(n_states):
        betas[k, 0] = params.get(f'const[{k}]', 0.0)
        for j in range(1, n_coef):
            betas[k, j] = params.get(f'x{j}[{k}]', 0.0)
    return betas


def _extract_transition_matrix(res, n_states):
    """Reconstruct the transition matrix from named parameters."""
    params = _param_lookup(res)
    trans_mat = np.zeros((n_states, n_states))

    for i in range(n_states):
        missing = []
        for j in range(n_states):
            key = f'p[{i}->{j}]'
            if key in params:
                trans_mat[i, j] = params[key]
            else:
                missing.append(j)

        if len(missing) == 1:
            trans_mat[i, missing[0]] = max(0.0, 1.0 - trans_mat[i].sum())
        elif trans_mat[i].sum() == 0:
            trans_mat[i, i] = 1.0

        row_sum = trans_mat[i].sum()
        if row_sum > 0:
            trans_mat[i] = trans_mat[i] / row_sum

    return trans_mat


def _fit_markov(y, X_exog, n_states=3, max_attempts=3):
    """
    Fit MarkovRegression with EM + multiple restarts.
    Suppresses convergence warnings (expected with EM on small samples).
    Falls back from 3→2 states if 3-state fails.
    """
    import logging
    logging.getLogger('statsmodels').setLevel(logging.ERROR)

    X_c = sm.add_constant(X_exog)

    for k in ([n_states] if n_states == 2 else [n_states, 2]):
        best_res, best_llf = None, -np.inf
        for attempt in range(max_attempts):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    mod = MarkovRegression(
                        endog=y.values,
                        k_regimes=k,
                        exog=X_c.values,
                        switching_variance=True,
                    )
                    res = mod.fit(maxiter=300, em_iter=200, disp=False,
                                  search_reps=5 * (attempt + 1))
                if np.isfinite(res.llf) and res.llf > best_llf:
                    best_llf = res.llf
                    best_res = res
            except Exception:
                continue
        if best_res is not None:
            if k < n_states:
                print(f"(fell back to {k}-state) ", end='', flush=True)
            return best_res, k
    return None, 0


def _markov_predict(res, X_test, n_states, last_probs):
    """Probability-weighted state-specific prediction for OOS data."""
    X_c = sm.add_constant(X_test).values if not isinstance(X_test, np.ndarray) \
        else np.column_stack([np.ones(len(X_test)), X_test])
    n_coef = X_c.shape[1]
    betas = _extract_betas(res, n_states, n_coef)
    state_preds = X_c @ betas.T            # (n_test, n_states)
    return state_preds @ last_probs[:n_states]


def cv_layer3(X, y, d, market, l1_fit, n_folds=3):
    """Walk-forward CV for Markov-switching (fewer folds — fitting is expensive)."""
    top_feats = _select_top_features(l1_fit)
    X_sub = X[top_feats]
    n = len(X_sub)
    folds = get_cv_folds(n, n_folds)
    all_pred, all_true = [], []

    for ts, te in folds:
        Xtr, ytr = X_sub.iloc[:ts], y.iloc[:ts]
        Xte, yte = X_sub.iloc[ts:te], y.iloc[ts:te]

        sc = StandardScaler()
        Xtr_s = pd.DataFrame(sc.fit_transform(Xtr), columns=top_feats)
        Xte_s = pd.DataFrame(sc.transform(Xte), columns=top_feats)

        res, k = _fit_markov(ytr, Xtr_s, n_states=3)
        if res is None:
            # Complete fallback to Layer 1 Ridge
            p = Ridge(alpha=10.0).fit(Xtr_s.values, ytr.values).predict(Xte_s.values)
        else:
            smooth = _smoothed_probs_array(res)
            last_probs = smooth[-1]
            p = _markov_predict(res, Xte_s, k, last_probs)

        all_pred.extend(p)
        all_true.extend(yte.values)

    all_pred, all_true = np.array(all_pred), np.array(all_true)
    return {
        'cv_rmse': mean_squared_error(all_true, all_pred) ** 0.5,
        'cv_da':   direction_accuracy(all_true, all_pred),
        'top_feats': top_feats,
    }


def fit_layer3(d, market, h, l1_fit, target_states=3):
    """Fit final Layer 3 Markov-switching on full training data."""
    X, y = make_X_y(d, market, h)
    top_feats = _select_top_features(l1_fit)
    X_sub = X[top_feats]

    sc = StandardScaler()
    X_scaled = pd.DataFrame(sc.fit_transform(X_sub), columns=top_feats,
                            index=X_sub.index)

    res, n_states = _fit_markov(y, X_scaled, n_states=target_states)
    if res is None:
        print(f"    WARNING: Markov-switching failed for {market} h={h}")
        return None

    params = _param_lookup(res)
    order = _order_states(res, n_states)
    smooth_probs = _smoothed_probs_array(res)
    smooth_probs_ordered = smooth_probs[:, order]

    # Extract state-specific coefficients (reordered)
    X_c = sm.add_constant(X_scaled)
    n_coef = X_c.shape[1]
    raw_betas = _extract_betas(res, n_states, n_coef)

    state_betas = {}
    state_variance = {}
    for ki, k in enumerate(order):
        state_betas[ki] = raw_betas[k]
        state_variance[ki] = params.get(f'sigma2[{k}]', np.nan)

    # Transition matrix (reordered)
    trans_mat = _extract_transition_matrix(res, n_states)
    trans_mat = trans_mat[np.ix_(order, order)]

    cv = cv_layer3(X, y, d, market, l1_fit)

    return {
        'result': res, 'scaler': sc, 'n_states': n_states,
        'top_feats': top_feats, 'feature_names': X.columns.tolist(),
        'state_betas': state_betas, 'state_variance': state_variance,
        'trans_mat': trans_mat,
        'smooth_probs': smooth_probs_ordered,
        'dates': d.loc[X.index, 'Date'].values,
        'state_order': order,
        'cv': cv, 'n_train': len(X),
    }


# ═══════════════════════════════════════════════════════════════════════════
# 9. UNIFIED TRAINING PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

def train_all(train_path, layers=None):
    """
    Train all requested layers and produce a comparison report.
    layers: list of layer names to run, e.g. ['L1', 'L2a', 'L2b', 'L3']
            defaults to all layers.
    """
    if layers is None:
        layers = ['L1', 'L2a', 'L2b', 'L3']
    layers = [l.upper() for l in layers]

    print("Loading and engineering features...")
    df_train = load_clean(train_path)
    d = engineer_features(df_train)

    fitted = {}       # (market, h, layer) -> model dict
    results = []      # comparison table rows

    for market in ['TTF', 'POWER', 'EUA']:
        for h in [1, 3, 5]:
            print(f"\n{'─'*60}")
            print(f"  {market}  h={h}")
            print(f"{'─'*60}")

            # ── Layer 1 (always needed — Layer 3 depends on it)
            print(f"    L1: Ridge-ARX ...", end=' ', flush=True)
            l1 = fit_layer1(d, market, h)
            fitted[(market, h, 'L1')] = l1
            cv1 = l1['cv']
            vs_naive = (cv1['cv_rmse'] - cv1['naive_rmse']) / cv1['naive_rmse'] * 100
            results.append({
                'market': market, 'h': h, 'layer': 'L1',
                'cv_rmse': cv1['cv_rmse'], 'cv_da': cv1['cv_da'],
                'naive_rmse': cv1['naive_rmse'], 'vs_naive': vs_naive,
                'note': f"α={l1['alpha']:.4f}",
            })
            print(f"RMSE={cv1['cv_rmse']:.5f}  DA={cv1['cv_da']:.1f}%")

            # ── Layer 2A
            if 'L2A' in layers:
                print(f"    L2a: Vol-switching ...", end=' ', flush=True)
                l2a = fit_layer2a(d, market, h)
                fitted[(market, h, 'L2a')] = l2a
                cv2a = l2a['cv']
                vs2a = (cv2a['cv_rmse'] - cv1['naive_rmse']) / cv1['naive_rmse'] * 100
                results.append({
                    'market': market, 'h': h, 'layer': 'L2a',
                    'cv_rmse': cv2a['cv_rmse'], 'cv_da': cv2a['cv_da'],
                    'naive_rmse': cv1['naive_rmse'], 'vs_naive': vs2a,
                    'note': f"lo={l2a['n_lo']} hi={l2a['n_hi']}",
                })
                print(f"RMSE={cv2a['cv_rmse']:.5f}  DA={cv2a['cv_da']:.1f}%")

            # ── Layer 2B
            if 'L2B' in layers:
                print(f"    L2b: GARCH-weighted ...", end=' ', flush=True)
                l2b = fit_layer2b(d, market, h)
                fitted[(market, h, 'L2b')] = l2b
                cv2b = l2b['cv']
                vs2b = (cv2b['cv_rmse'] - cv1['naive_rmse']) / cv1['naive_rmse'] * 100
                results.append({
                    'market': market, 'h': h, 'layer': 'L2b',
                    'cv_rmse': cv2b['cv_rmse'], 'cv_da': cv2b['cv_da'],
                    'naive_rmse': cv1['naive_rmse'], 'vs_naive': vs2b,
                    'note': l2b['vol_method'],
                })
                print(f"RMSE={cv2b['cv_rmse']:.5f}  DA={cv2b['cv_da']:.1f}%")

            # ── Layer 3
            if 'L3' in layers:
                print(f"    L3: Markov-switching (3-state) ...", end=' ', flush=True)
                l3 = fit_layer3(d, market, h, l1)
                if l3 is not None:
                    fitted[(market, h, 'L3')] = l3
                    cv3 = l3['cv']
                    vs3 = (cv3['cv_rmse'] - cv1['naive_rmse']) / cv1['naive_rmse'] * 100
                    results.append({
                        'market': market, 'h': h, 'layer': 'L3',
                        'cv_rmse': cv3['cv_rmse'], 'cv_da': cv3['cv_da'],
                        'naive_rmse': cv1['naive_rmse'], 'vs_naive': vs3,
                        'note': f"feats={len(l3['top_feats'])}",
                    })
                    print(f"RMSE={cv3['cv_rmse']:.5f}  DA={cv3['cv_da']:.1f}%")
                else:
                    print("FAILED — convergence issue")

    # ── Print comparison report
    _print_comparison(results, fitted, layers)

    return fitted, d, results


def _print_comparison(results, fitted, layers):
    """Pretty-print cross-layer comparison."""
    print("\n\n" + "=" * 80)
    print("THREE-LAYER MODEL COMPARISON")
    print("=" * 80)
    print(f"{'Market':6} {'h':2}  {'Layer':5}  {'CV_RMSE':9}  {'vs Naive':9}  "
          f"{'CV_DA':7}  {'Note'}")
    print("-" * 80)

    prev_mkt = ''
    for r in results:
        sep = '' if r['market'] == prev_mkt else '\n' if prev_mkt else ''
        prev_mkt = r['market']
        print(f"{sep}{r['market']:6} {r['h']:2}  {r['layer']:5}  "
              f"{r['cv_rmse']:9.5f}  {r['vs_naive']:+8.1f}%  "
              f"{r['cv_da']:6.1f}%  {r['note']}")

    # ── Layer 1 top features
    print(f"\n{'─'*80}")
    print("LAYER 1 — Top Ridge coefficients (h=1)")
    print(f"{'─'*80}")
    for market in ['TTF', 'POWER', 'EUA']:
        key = (market, 1, 'L1')
        if key not in fitted:
            continue
        m = fitted[key]
        coefs = sorted(zip(m['feature_names'], m['model'].coef_),
                       key=lambda x: abs(x[1]), reverse=True)
        print(f"\n  {market}:")
        for fname, coef in coefs[:6]:
            print(f"    {coef:+.5f}  {fname}")

    # ── Layer 3 regime analysis
    if 'L3' in layers:
        print(f"\n{'─'*80}")
        print("LAYER 3 — Markov-Switching Regime Analysis (h=1)")
        print(f"{'─'*80}")
        default_state_labels = {0: 'Normal', 1: 'Dual-stress', 2: 'Gas crisis'}

        for market in ['TTF', 'POWER', 'EUA']:
            key = (market, 1, 'L3')
            if key not in fitted:
                continue
            l3 = fitted[key]
            n_states = l3['n_states']
            state_labels = {
                k: default_state_labels.get(k, f'State {k}') for k in range(n_states)
            }
            print(f"\n  {market}  (features: {', '.join(l3['top_feats'])})")

            # State summary
            probs = l3['smooth_probs']
            for k in range(n_states):
                freq = (probs[:, k] > 0.5).mean() * 100
                var = l3['state_variance'].get(k, np.nan)
                print(f"    State {k} ({state_labels[k]}): "
                      f"σ²={var:.6f}  freq={freq:.1f}%")

            # Transition matrix
            print(f"    Transition matrix (rows=from, cols=to):")
            tm = l3['trans_mat']
            header = '  '.join(f'{state_labels[j][:10]:>10}' for j in range(n_states))
            print(f"    {'':15} {header}")
            for i in range(n_states):
                row_str = '  '.join(f'{tm[i,j]:.3f}' for j in range(n_states))
                print(f"    {state_labels[i]:15} {row_str}")

            # State-specific betas
            print(f"    Regime-specific intercepts:")
            for k in range(n_states):
                beta0 = l3['state_betas'][k][0]
                print(f"      {state_labels[k]}: {beta0:+.6f}")


# ═══════════════════════════════════════════════════════════════════════════
# 10. PREDICT (OOS — all layers)
# ═══════════════════════════════════════════════════════════════════════════

def predict_all(fitted, new_path, train_d):
    """Generate OOS forecasts for all fitted layers."""
    print("\nLoading OOS data...")
    df_new = load_clean(new_path)
    df_combined = pd.concat([train_d, df_new], ignore_index=True)
    d_new = engineer_features(df_combined)
    oos_start = df_new['Date'].min()

    all_preds = {}

    for market in ['TTF', 'POWER', 'EUA']:
        for h in [1, 3, 5]:
            feats = FEAT_FNS[market](d_new)
            X_new = pd.DataFrame(feats, index=d_new.index)
            X_oos = X_new[d_new['Date'] >= oos_start].dropna()
            if X_oos.empty:
                continue

            dates = d_new.loc[X_oos.index, 'Date'].values
            pred_row = {'date': dates}

            # ── Layer 1
            key1 = (market, h, 'L1')
            if key1 in fitted:
                m = fitted[key1]
                X_s = m['scaler'].transform(X_oos[m['feature_names']])
                pred_row[f'L1'] = m['model'].predict(X_s)

            # ── Layer 2A
            key2a = (market, h, 'L2a')
            if key2a in fitted:
                m = fitted[key2a]
                rvol = d_new[m['rvol_col']].reindex(X_oos.index)
                vs = (rvol > m['threshold']).astype(int).values
                p = np.zeros(len(X_oos))
                for i in range(len(X_oos)):
                    xi = X_oos[m['feature_names']].values[i:i+1]
                    if vs[i] == 0:
                        p[i] = m['model_lo'].predict(m['scaler_lo'].transform(xi))[0]
                    else:
                        p[i] = m['model_hi'].predict(m['scaler_hi'].transform(xi))[0]
                pred_row['L2a'] = p

            # ── Layer 2B
            key2b = (market, h, 'L2b')
            if key2b in fitted:
                m = fitted[key2b]
                X_s = m['scaler'].transform(X_oos[m['feature_names']])
                pred_row['L2b'] = m['model'].predict(X_s)

            # ── Layer 3
            key3 = (market, h, 'L3')
            if key3 in fitted:
                m = fitted[key3]
                X_sub = X_oos[m['top_feats']]
                X_s = sm.add_constant(
                    pd.DataFrame(m['scaler'].transform(X_sub),
                                 columns=m['top_feats']))
                # Use last smoothed probs as regime weights for OOS
                last_probs = m['smooth_probs'][-1]
                betas = np.array([m['state_betas'][k] for k in range(m['n_states'])])
                state_preds = X_s.values @ betas.T
                pred_row['L3'] = state_preds @ last_probs

            all_preds[(market, h)] = pd.DataFrame(pred_row)
            layers_done = [c for c in pred_row if c != 'date']
            print(f"  {market} h={h}: {len(dates)} OOS rows "
                  f"({', '.join(layers_done)})")

    return all_preds


# ═══════════════════════════════════════════════════════════════════════════
# 11. MAIN
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import sys

    train_path = None
    predict_path = None
    layer_arg = None

    for i, arg in enumerate(sys.argv):
        if arg == '--train'   and i+1 < len(sys.argv):
            train_path = sys.argv[i+1]
        if arg == '--predict' and i+1 < len(sys.argv):
            predict_path = sys.argv[i+1]
        if arg == '--layer'   and i+1 < len(sys.argv):
            layer_arg = sys.argv[i+1]

    if train_path is None:
        train_path = 'data/k2_clean.csv'

    # Parse layers
    if layer_arg:
        layers = [l.strip() for l in layer_arg.split(',')]
    else:
        layers = ['L1', 'L2a', 'L2b', 'L3']

    fitted, d_train, results = train_all(train_path, layers=layers)

    if predict_path:
        preds = predict_all(fitted, predict_path, d_train)
        print("\nOOS predictions ready:", list(preds.keys()))
