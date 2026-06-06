# Direction: Dynamics of β Over Time

## Priority: HIGH (strengthens novelty claim)

## Goal
Analyze how the "temperature" parameter β changes over time and show it tracks macroeconomic events.

## Hypothesis
β (inverse temperature / spending concentration) is a macro-indicator derivable from micro-data. It should:
- Drop before holidays (population "heats up")
- Spike during crises (population "cools down")  
- Show weekly/monthly patterns
- Correlate with external economic indicators (CPI, consumer confidence index)

## Method
1. Run `calc_distr_params()` for every date in both datasets
2. Extract β(t) time series (separately for MLE and MLS)
3. Also extract x0(t) and α(t) time series
4. Analyze:
   - Trend, seasonality, stationarity tests (ADF)
   - Correlation with total daily spending
   - Correlation with external indicators if available
   - Event detection: COVID lockdown (March 2020), New Year peaks, summer dips
5. Forecasting: can we predict β(t+1) from β(t), ..., β(t-k)?
   - ARIMA / exponential smoothing
   - Compare with naive baseline

## Expected Deliverables
- Figure: β(t) time series with annotated events
- Figure: β vs total activity scatter plot (confirming ρ ≈ -0.57)
- Table: correlation of β with external indicators
- If forecasting works: β forecast → distribution forecast → spending forecast

## Why This Matters
- Shows the model is not just a static fit but captures dynamics
- β is a novel macro-indicator derived from transaction micro-data
- Forecasting β = forecasting the shape of the spending distribution
- This directly addresses "limited novelty" reviewer complaint

## Notebook: `notebooks/03_beta_dynamics.ipynb`
