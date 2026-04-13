# K2 Energy — European Energy Futures Forecasting

**Fordham University × K2 Energy Collaboration | Phase 1**

A three-layer machine learning model for forecasting European energy futures prices across three markets and three time horizons.

---

## Markets & Horizons

| Market | Instrument | Horizons |
|--------|-----------|---------|
| TTF Natural Gas | Month-1 futures | h = 1, 3, 5 trading days |
| German Power | Day-ahead | h = 1, 3, 5 trading days |
| EUA Emissions | Cal-year futures | h = 1, 3, 5 trading days |

---

## Model Architecture

The model is structured as three progressive layers, each adding complexity on top of the last:

- **Layer 1 — Ridge-ARX Baseline:** Regularized linear model (Ridge/L2) trained on a structured feature set including AR lags, intermarket returns, weather/demand signals, and regime indicators. Alpha tuned via walk-forward cross-validation.

- **Layer 2A — Vol-State Switching:** Splits training data into high/low volatility regimes using the 20-day realized volatility (RVOL20) and fits a separate Ridge model per regime. At prediction time, routes to the appropriate model based on current vol state.

- **Layer 2B — GARCH-Weighted Ridge:** Estimates conditional volatility via GARCH(1,1) (or EWMA fallback) and downweights high-variance observations during fitting, so crisis-period outliers don't dominate coefficient estimates.

- **Layer 3 — Markov-Switching ARX:** Fits a 3-state endogenous Markov regime-switching model. The three states discovered from data correspond to: Normal market, Dual-stress (elevated gas + coal), and Gas crisis (collapsed coal-gas buffer).

---

## Repository Structure

```
KtE/
├── model/
│   └── K2E_Model_V2.py       # Main model (all four layers)
├── data/
│   ├── k2_clean.csv           # Primary training data (2021–2024, 1020 trading days)
│   └── Dataset 2021-2024_vJL.xlsx
├── docs/
│   ├── reports/               # Phase 1 report and documentation
│   ├── explainers/            # HTML pipeline and results explainers
│   └── reference/             # Academic reference PDFs
├── Readings/
│   ├── Reading_Summaries.md   # Summaries of all reference papers
│   └── *.pdf                  # Academic papers underpinning the model
├── requirements.txt
└── README.md
```

---

## Setup

**1. Create and activate a virtual environment:**
```bash
python3 -m venv venv
source venv/bin/activate      # macOS/Linux
venv\Scripts\activate         # Windows
```

**2. Install dependencies:**
```bash
pip install -r requirements.txt
```

---

## Usage

**Train all layers:**
```bash
python model/K2E_Model_V2.py --train "data/k2_clean.csv"
```

**Train specific layers:**
```bash
python model/K2E_Model_V2.py --train "data/k2_clean.csv" --layer "L1"
python model/K2E_Model_V2.py --train "data/k2_clean.csv" --layer "L1,L2a,L2b"
```

Available layer flags: `L1`, `L2a`, `L2b`, `L3`

**Generate out-of-sample predictions:**
```bash
python model/K2E_Model_V2.py --train "data/k2_clean.csv" --predict "path/to/new_data.xlsx"
```

---

## Input Data Format

The model accepts CSV or Excel files. Excel files should contain a sheet named `k2_clean` or `Data`. Key expected columns include price log-returns (`LR_TTF`, `LR_POWER`, `LR_EUA`, etc.), meteorological variables (`MF_TEMPERATURE_*`), storage data (`MF_EU_STORAGE_*`), and supply/flow data (`LR_LNG_FLOW`, `LR_NORWAY_GAS`, etc.).

See `docs/reference/energy_dataset_levels_dictionary_clean.pdf` for the full data dictionary.

---

## Phase 1 Results (Layer 1 Baseline)

| Market | h | CV RMSE | Direction Accuracy |
|--------|---|---------|--------------------|
| TTF | 1 | 0.0576 | 53.3% |
| TTF | 3 | 0.1053 | 54.2% |
| TTF | 5 | 0.1354 | 51.5% |
| Power | 1 | 0.0580 | 49.4% |
| Power | 3 | 0.1037 | 52.0% |
| Power | 5 | 0.1358 | 48.1% |
| EUA | 1 | 0.0277 | 47.7% |
| EUA | 3 | 0.0488 | 47.3% |
| EUA | 5 | 0.0643 | 47.2% |

TTF achieves 53–54% directional accuracy at h=1 and h=3, above the 50% random baseline. All metrics are on log-returns; the naive benchmark is the random walk (predict zero return).

---

## Key References

- Berrisch & Ziel (2022) — Distributional modeling of natural gas prices
- Hulshof, van der Maat & Mulder (2016) — TTF market fundamentals
- Lutz, Pigorsch & Rotfuß (2013) — Nonlinearity in EUA price dynamics
- Zachmann & von Hirschhausen (2008) — Asymmetric EUA cost pass-through
- Byun & Cho (2013) — Forecasting carbon futures volatility
- Lehna, Scheller & Herwartz (2022) — Day-ahead electricity price forecasting

Full paper summaries are in `Readings/Reading_Summaries.md`.
