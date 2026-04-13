# Readings — Summaries & Key Findings

*K2 Energy / Fordham Collaboration | Compiled April 2026*

---

## 1. A Hybrid SARIMA Wavelet Transform Method for Sales Forecasting
**Choi, Yu, Au (2010) | Decision Support Systems**

**What it does:** Proposes SW — a hybrid forecasting model combining SARIMA with wavelet transform — for volatile sales patterns.

**Key Findings:**
- SW outperforms pure SARIMA, linear extrapolation with seasonal adjustment (CSD+LESA), and evolutionary neural networks (ENN) when sales patterns are highly volatile.
- Wavelet transform decomposes a time series into multiple scales, allowing SARIMA to model each component separately — the hybrid captures both trend/seasonality and high-frequency noise.
- SW's edge is strongest when the signal has high non-stationarity and irregular spikes (e.g., fashion retail).
- The paper identifies which time series features (volatility, trend strength, seasonality index) determine when SW outperforms SARIMA alone.

**Relevance to K2:** Methodological precedent for hybrid decomposition-based forecasting; relevant if we consider wavelet pre-processing as an enhancement to the Ridge-ARX baseline.

---

## 2. Capturing the Dynamics of the China Crude Oil Futures: Markov Switching, Co-Movement, and Volatility Forecasting
**Liu & Lee (2021) | Energy Economics**

**What it does:** Analyzes China's INE crude oil futures (launched March 2018) through Markov regime-switching, dynamic correlations, and volatility forecasting frameworks.

**Key Findings:**
- The COVID-19 pandemic in early 2020 triggered a structural shift from a *stable* to a *volatile* Markov regime — regimes are driven by external shocks, not gradual drift.
- INE–WTI and INE–Brent dynamic conditional correlations are high but more volatile and lower than the WTI–Brent correlation, indicating China is integrating into global oil markets but remains somewhat distinct.
- Brent crude futures improve INE volatility forecasting — cross-market information adds value.
- MIDAS (Mixed Data Sampling) incorporating intraday realized measures is the recommended volatility framework, especially when intraday behavior differs sharply across time.
- Financial uncertainty from global and U.S. markets negatively affects INE futures; China is the least affected of the major regions analyzed.

**Relevance to K2:** Validates Markov regime-switching for energy futures; confirms that intraday realized volatility measures (RVOL) improve forecasting — directly motivates using RVOL5/RVOL20 in the K2 model.

---

## 3. Cross-Commodity News Transmission and Volatility Spillovers in the German Energy Markets
**Green, Larsson, Lunina, Nilsson (2018) | Journal of Banking and Finance**

**What it does:** Examines how price shocks in gas, coal, and carbon (CO₂) transmit into electricity price volatility in Germany (2008–2016), using a VAR-BEKK model with asymmetric innovations and volatility impulse response functions.

**Key Findings:**
- Coal and gas generate non-negligible volatility spillovers to electricity prices **throughout the entire sample period** — they are permanent, structural drivers of power price variance.
- Carbon (EUA) spillovers are highly time-varying: negligible in early and late sample years but large and variable during 2011–2014 (the period of EU ETS Phase 2 uncertainty and debt crisis).
- Spillover magnitudes differ by commodity and regime; gas shocks tend to be larger and faster-transmitting than coal shocks.
- Asymmetric effects matter: using a Skew-Student BEKK model materially improves fit vs. standard Gaussian assumptions.

**Relevance to K2:** Direct empirical basis for including coal and gas log-returns as cross-market predictors in the German Power model. Confirms the time-varying role of EUA in the volatility structure — supports using RVOL and regime indicators.

---

## 4. Distributional Modeling and Forecasting of Natural Gas Prices
**Berrisch & Ziel (2022) | Journal of Forecasting**

**What it does:** Builds probabilistic state-space models for European TTF day-ahead and month-ahead gas prices, explicitly modeling heavy tails, heteroscedasticity, and asymmetric return distributions.

**Key Findings:**
- Gas prices exhibit heavy tails, conditional heteroscedasticity, and asymmetry in differences — modeling log-returns is essential, not optional.
- State-space time series model under a skewed, heavy-tailed distribution outperforms all benchmarks.
- Significant predictors include: autocorrelation, seasonality, risk premia, temperature, EU storage levels, EUA prices, and related fuel prices (oil, coal, electricity).
- The proposed model yields a **13% CRPS reduction** for day-ahead and **9% for month-ahead** vs. the best benchmark — improvement comes mainly from volatility and tail modeling, not the mean forecast.
- Probabilistic forecasting (density/CRPS) is more appropriate than point forecasting for gas in risk management contexts.

**Relevance to K2:** Direct methodological foundation. Confirms the feature set used in the K2 model (storage, temperature, EUAs, fuel prices, log-returns). Motivates Layer 2B GARCH-weighting as a way to capture heteroscedasticity. The 13% improvement from tail-aware models suggests Phase 2 distributional extensions could be high-value.

---

## 5. Efficient Modeling and Forecasting of Electricity Spot Prices
**Ziel, Steinert, Husmann (2015) | Energy Economics**

**What it does:** Develops a periodic VAR-TARCH model for hourly German electricity prices at EPEX (2010–2014), estimated via iteratively reweighted Lasso.

**Key Findings:**
- Electricity prices have distinct stylized facts requiring specialized treatment: intraday periodicity, spikes, leverage effects, and strong renewable energy dependency.
- Wind and solar power feed-in significantly affect price levels and volatility — negative price episodes linked to excess renewables.
- A leverage effect is documented: downward price shocks increase subsequent volatility more than upward shocks of equal magnitude.
- Holiday effects and daylight saving time significantly affect wind/solar patterns and therefore prices.
- Lasso regularization is appropriate for high-dimensional hourly specifications (many lags across 24 hours); however, the paper's context is short-term intraday forecasting, not multi-day forecasting.
- Outperforms leading benchmark models including naive seasonal and ARIMA-based approaches.

**Relevance to K2:** Confirms that load, wind, and solar are core predictors for German Power — directly motivates including `LR_WIND`, `LR_SOLAR`, `LR_LOAD` in the feature block. Documents the leverage effect as a rationale for GARCH-type volatility weighting.

---

## 6. Forecasting the European Carbon Market
**Koop & Tole (2011) | Strathclyde Discussion Papers in Economics**

**What it does:** Applies Dynamic Model Averaging (DMA) to forecast EU ETS carbon (EUA) daily prices, allowing both model coefficients and the model itself to evolve over time.

**Key Findings:**
- The EU ETS has many institutional features (Phase transitions, banking restrictions, regulatory changes) that cause pronounced structural breaks — static models fail.
- DMA outperforms conventional regression models by allowing coefficient time-variation AND model-set change over time.
- Different fundamental drivers have varying importance over time: some are consistently relevant (coal, gas prices) while others are episodically relevant (policy events, banking rule changes).
- Strong evidence of market inefficiency in the early years of the EU ETS — the market matured over time, making forecasting harder in later phases.
- Carbon prices are predictable in the short term using energy price fundamentals, but the relationships are highly non-stationary.

**Relevance to K2:** Motivates the time-varying regime approach in Layer 3 (Markov switching) rather than a static linear model. Identifies coal and gas prices as the most consistently important EUA price drivers — consistent with K2 feature selection. The DMA framework is an alternative worth comparing against in Phase 2.

---

## 7. First Evidence of Asymmetric Cost Pass-Through of EU Emissions Allowances: Examining Wholesale Electricity Prices in Germany
**Zachmann & von Hirschhausen (2008) | Economics Letters**

**What it does:** Tests the "rockets and feathers" hypothesis — that rising EUA prices pass through more strongly to wholesale electricity prices than falling EUA prices — using an autoregressive distributed lag (ADL) model for German power markets.

**Key Findings:**
- **Confirmed asymmetry:** Rising EUA prices have a significantly larger effect on German wholesale electricity prices than falling EUA prices. A 60% EUA price drop in April 2006 led to only an 8% electricity price decline.
- EUA prices are treated as opportunity costs by generators even when allowances are freely allocated.
- The asymmetry is consistent with oligopolistic market power or menu costs — not merely pass-through arithmetic.
- EUA cost pass-through is higher for mid-load coal-fired plants than for peak gas-fired plants, due to CO₂ intensity differences.

**Relevance to K2:** Direct justification for splitting EUA log-returns into positive (`LR_EUA_pos`) and negative (`LR_EUA_neg`) components in the German Power model. This is the key citation for the asymmetric feature design used in K2's Power feature block.

---

## 8. Forecasting Carbon Futures Volatility Using GARCH Models with Energy Volatilities
**Byun & Cho (2013) | Energy Economics**

**What it does:** Compares three approaches to forecasting EUA futures volatility: GARCH-type models, implied volatility from carbon options, and the k-nearest neighbor (k-NN) historical volatility model. Also tests whether energy market volatilities (Brent, coal, gas, electricity) add forecasting value.

**Key Findings:**
- **GARCH-type models outperform** implied volatility and k-NN for EUA futures — because carbon options have very low trading volume and implied vol carries little information.
- GARCH outperforms k-NN especially in out-of-sample settings, confirming the value of parametric volatility models for this asset class.
- **Brent oil, coal, and electricity volatilities** significantly improve EUA volatility forecasts — cross-market realized volatility has predictive content.
- Natural gas volatility was not found to independently improve EUA forecasts (after other energy markets are included).
- Results support including energy market RVOL as features in EUA forecasting models.

**Relevance to K2:** Direct citation basis for including `RVOL20_TTF` as a cross-market spillover feature in the EUA model (Layer 1 feature block). Also validates the use of GARCH/EWMA weighting in Layer 2B. Motivates including Brent and coal volatility features.

---

## 9. Forecasting Crude Oil Futures Price Using Machine Learning Methods: Evidence from China
**Guo, Huang, Li, Li (2023) | Energy Economics**

**What it does:** Benchmarks seven machine learning models (RNN, LSTM, GRU, SVR, MLP, CNN, BP) for INE crude oil futures price forecasting using daily data from March 2018 to February 2023.

**Key Findings:**
- **GRU outperforms all other models** in forecast accuracy and stability for China INE crude oil futures — outperforms LSTM, CNN, and traditional models.
- Including multiple influencing factors (macro variables, financial indicators, volatility proxies, related commodity prices) materially improves forecasting accuracy across all models.
- Simple neural network models (BP, MLP) underperform more complex architectures (LSTM, GRU) especially at longer horizons.
- INE crude oil futures are less efficient than WTI/Brent — this means predictability is higher, and ML models have more opportunity to extract signal.
- Feature importance results align with international benchmarks: oil supply/demand fundamentals, financial uncertainty, and cross-asset prices matter most.

**Relevance to K2:** Provides a comparative ML benchmark. Suggests that if Ridge-ARX underperforms at multi-day horizons, GRU-type recurrent networks are a natural next architecture — relevant for Phase 2. Also confirms the value of multi-feature input over univariate approaches.

---

## 10. Forecasting Day-Ahead Electricity Prices: A Comparison of Time Series and Neural Network Models
**Lehna, Scheller, Herwartz (2022) | Energy Economics**

**What it does:** Compares four models for German day-ahead electricity spot price forecasting at 1-day, 7-day, and 30-day horizons: SARIMA(X), LSTM, CNN-LSTM, and two-stage VAR with external regressors.

**Key Findings:**
- **LSTM achieves the best average performance** across horizons; the two-stage VAR follows closely and outperforms LSTM at short (1-day) horizons.
- **Combining LSTM + VAR outperforms either model alone** — model averaging / ensemble is better than any single method.
- Including external regressors (consumer load, fuel prices, CO₂, solar radiation, wind speed) improves all models, confirming that structural relationships matter even in near-efficient markets.
- CNN-LSTM hybrid does not consistently outperform standard LSTM, suggesting the benefit of convolutional layers is marginal for this dataset.
- Performance gap between models narrows at longer horizons — fundamental uncertainty dominates at 30 days.

**Relevance to K2:** Validates the ARX-style multi-regressor framework for Power forecasting. Confirms load, fuel, CO₂, and weather as core external regressors — aligns directly with the K2 Power feature set. The finding that combining time-series + neural approaches outperforms either alone motivates the multi-layer architecture in K2.

---

## 11. Market Fundamentals, Competition and Natural-Gas Prices
**Hulshof, van der Maat, Mulder (2016) | Energy Policy**

**What it does:** Examines the determinants of the TTF day-ahead gas price (2011–2014) to assess whether gas prices are driven by fundamentals or market power, using error correction and time series models.

**Key Findings:**
- **Weather (temperature) and storage availability are the dominant drivers** of TTF prices — market fundamentals, not market power or oil-linkage, set prices.
- The oil price has only a **small positive impact** on gas prices; the coal price has **no direct effect** — oil-indexation in European gas pricing had already substantially weakened by 2011–2014.
- Supply-side concentration (HHI of suppliers) did **not** affect price movements — the market was competitive in this sense.
- Wind electricity production is negatively correlated with gas prices (more wind → less gas-fired generation → lower gas demand).
- Gas prices show mean-reverting dynamics: deviations from fundamentals correct over time.

**Relevance to K2:** Core literature citation for TTF feature selection. Justifies including temperature anomaly, EU storage, and wind generation as TTF predictors. The finding that oil and coal have limited effects aligns with their lower coefficient weights in the Ridge output. Confirms the mean-reversion AR structure (negative lag-1 coefficient) is correct for TTF.

---

## 12. Nonlinearity in Cap-and-Trade Systems: The EUA Price and Its Fundamentals
**Lutz, Pigorsch, Rotfuß (2013) | Energy Economics**

**What it does:** Estimates a Markov regime-switching model for EUA prices to identify whether the relationship between EUA prices and their fundamental drivers (energy prices, macroeconomic risk, weather) is nonlinear and time-varying.

**Key Findings:**
- **Two distinct regimes identified:** a low-volatility regime and a high-volatility regime — relationships between EUA and its fundamentals differ substantially across them.
- The **high-volatility regime** is predominant during: (1) the 2008–09 financial crisis, and (2) the 2011–12 European debt crisis — both periods of uncertainty about EU ETS stringency.
- **Gas price** has a significant positive impact on EUA in **both** regimes — the most consistent driver.
- **Coal price** is significant (positive) only during high-volatility regime; **oil price** only during low-volatility regime.
- **European equity index** has positive, significant impact in both regimes — EUA is linked to economic activity levels (more activity = more emissions demand).
- Temperature (heating degree days) has weaker, inconsistent effects — less important than for gas.

**Relevance to K2:** Direct motivation for Layer 3 Markov-switching in the EUA model. Confirms that coal × regime and TTF are the most reliable EUA predictors — consistent with K2's feature interactions. Reinforces why a static linear model is inadequate for EUA and why regime-conditioned models (Layers 2A, 3) are needed.

---

## Cross-Paper Themes

| Theme | Papers |
|-------|--------|
| Regime-switching is necessary for energy markets | #2, #6, #12 |
| Log-returns / first-differences required (I(1) prices) | #4, #11 |
| Cross-commodity volatility spillovers are significant | #3, #8 |
| Temperature & storage dominate gas prices | #4, #11 |
| Load, wind, solar dominate power prices | #5, #10 |
| Gas + coal + equity drive EUA prices | #6, #12 |
| Asymmetric EUA pass-through to electricity | #7 |
| Hybrid/multi-layer models outperform single approaches | #1, #10 |
| RVOL features add value beyond GARCH-only | #2, #8 |
| ML (GRU/LSTM) competitive but not always necessary over well-specified ARX | #9, #10 |
