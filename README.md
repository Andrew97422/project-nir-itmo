# thermo-consumer

> A modified Maxwell–Boltzmann model that turns individual banking transactions into an interpretable, forecastable description of population-level consumer activity.

Each consumer is treated as a particle in a three-dimensional "value space" (survival, socialization, self-realization). The aggregate distribution of consumer activity is then modeled by a **modified Maxwell–Boltzmann distribution** whose single temperature parameter β tracks — and forecasts — macro-level spending behavior.

```
f(x) = B · (x − x₀)^α · exp(−β (x − x₀)²),     x > x₀
```

The model is derived from a maximum-entropy argument (not just fitted), benchmarked against eight standard alternatives, and shown to produce a temperature parameter β(t) that behaves as a stationary, calendar-sensitive, **forecastable macroeconomic indicator**.

This repository contains the full research code, analysis notebooks, figures, and the accompanying paper.

---

## Background

The model adapts methods from statistical physics to behavioral economics. In the kinetic theory of gases, the Maxwell–Boltzmann distribution describes particle speeds at thermal equilibrium. Here, a consumer's daily **activity** `x` (the Euclidean norm of inflation-adjusted spend across three value categories) plays the role of particle speed, and the fitted parameter `β` plays the role of an inverse temperature of the consumer population.

Two pieces of theory motivate the functional form:

- **[Jaynes' maximum-entropy principle](https://en.wikipedia.org/wiki/Principle_of_maximum_entropy)** — the modified distribution is the *unique* maximum-entropy density on `x > x₀` under a fixed mean-squared-activity constraint, with density of states `g(x) = (x − x₀)^α`.
- **The [Sandomirskiy–Tamuz theorem](https://arxiv.org/abs/1810.01278)** — the Boltzmann exponential family is the only distribution family that preserves independence of uncoupled subsystems, giving principled justification for applying it to populations of independent consumers.

The work is framed as a small step toward [Hilbert's sixth problem](https://en.wikipedia.org/wiki/Hilbert%27s_sixth_problem) in a socio-economic setting: a formal transition between the *discrete* (individual) and *continuous* (population) description of consumption.

---

## Usage

Fit the modified distribution to consumer activity and read off the parameters:

```python
from src import data_schema, model

# 1. Build the per-client daily activity table from raw transactions.
#    require_all_axes=True (default) keeps only "diversified" consumers who
#    are active across all three value categories on the given date.
individual = data_schema.load_individual_real(
    "data/dataset10k.csv",
    "data/mcc_mapping.csv",
    dataset_id=data_schema.DATASET_1,
)

# 2. Fit the modified Maxwell–Boltzmann distribution for one date.
#    x0 is fixed to (just below) the minimum activity; B, beta and alpha
#    are optimized. Returns a one-row DataFrame of params + fit metrics.
fit = model.calc_distr_params(individual, date="2019-06-17", model_type="modified")
print(fit[["beta", "x0", "alpha", "rmse", "ks_statistic", "p_value"]])
#    beta    x0   alpha    rmse  ks_statistic  p_value
#    0.71  3.19    2.39  0.0155          0.20     0.59
```

To fit a raw histogram directly, call `model.fit_methods(x, y, method="MLS", model_type="modified")`, which returns the full parameter vector `[B, beta, x0, alpha]`.

Analyze β as a time series and forecast it (this is the headline scientific result):

```python
from src import dynamics

beta_df  = dynamics.compute_beta_series(individual)        # one β per date
adf      = dynamics.stationarity_test(beta_df["beta"])     # ADF stat ≈ −9.36, p < 1e-4
corr     = dynamics.correlate_beta_activity(beta_df)       # Pearson ρ ≈ −0.32, p ≈ 0.007
forecast = dynamics.forecast_beta(beta_df["beta"])         # ARIMA RMSE 0.175 vs naive 0.204
```

The complete, reproducible analysis lives in the [notebooks](#repository-layout) — start there to regenerate every number and figure in the paper.

---

## API

All functionality is exposed through six modules under [`src/`](src). Activity `x` is dimensionless (inflation-adjusted, log-norm units); dates are `str` or `pandas.Timestamp`.

### `src/model.py` — the distribution and its fitting

| Function | Description |
|---|---|
| `mod_maxwell_boltzmann(x, B, beta, x0, alpha)` | Modified MB density. Returns `np.ndarray`. |
| `clas_maxwell_boltzmann(x, B, beta)` | Classical MB density (α = 2, x₀ = 0), used as a baseline. |
| `fixed_x0(x_data)` | Data-adaptive threshold `x₀ = X0_FRACTION · min(x_data)` (`X0_FRACTION = 0.999`). Removes the arbitrary-constant problem. Returns `float`. |
| `fit_methods(x_data, y_data, method, model_type='modified')` | Fit a histogram. `method` ∈ `{'MLS', 'MLE'}`; `model_type` ∈ `{'modified', 'classical'}`. Returns the full parameter vector `[B, beta, x0, alpha]` (`list`). |
| `calc_distr_params(individual, date, model_type='modified')` | Build the 30-bin activity histogram for a date and fit it. Returns a one-row `pandas.DataFrame` with columns `date, B, beta, x0, alpha, method, ks_statistic, p_value, wasserstein_distance, rmse`. |
| `evaluate_fit(x_data, y_data, model_type, params)` | Compute goodness-of-fit for a given parameter vector. Returns fit metrics (`rmse`, `ks_statistic`, `p_value`, `wasserstein_distance`). |
| `analyze_results(results_df)` | Aggregate per-date fit results into summary statistics. Returns `pandas.DataFrame`. |

Parameter bounds during fitting (`model_type='modified'`): `B ∈ (0, ∞)`, `beta ∈ [0, 1]`, `alpha ∈ [1.5, 3.5]`; `x₀` is held fixed at `fixed_x0(x_data)`.

### `src/data_schema.py` — transactions → activity

| Function | Description |
|---|---|
| `load_individual_real(path, mcc_map_path, dataset_id=None)` | One-call helper: load a raw bank CSV plus the MCC-category mapping and build the per-client daily activity table. |
| `build_individual(df, dataset_id=None, require_all_axes=True)` | Build the activity table from an in-memory transaction `DataFrame`. `require_all_axes=True` (default) keeps only diversified consumers (active in all three categories). |
| `build_individual_streaming(path, ...)` | Memory-bounded variant for large CSVs. |
| `activity_for_date(df, date, min_clients=50)` | Activity vector for one date; returns `None` if fewer than `min_clients` are active. |
| `adjust_for_inflation(df, dataset_id)` | Apply monthly inflation factors to raw amounts. |

`AXIS_COLS = ('s', 'so', 'sr')` — survival, socialization, self-realization. Activity `x` is the Euclidean norm over these axes (Eq. 1–2 of the paper).

### `src/dynamics.py` — β(t) as a macroeconomic indicator

| Function | Description |
|---|---|
| `compute_beta_series(individual, ...)` | Fit one β per date over the dataset. Returns `DataFrame[date, beta, ...]`. |
| `stationarity_test(series)` | Augmented Dickey–Fuller test. Returns `dict` with `adf_statistic`, `p_value`. |
| `correlate_beta_activity(beta_df)` | Pearson & Spearman correlation of β with total population activity. Returns `dict`. |
| `detect_events(beta_df, ...)` | Compare mean β inside vs. outside calendar-event windows (New Year, summer). Returns `dict`. |
| `forecast_beta(series)` | ARIMA forecast of β(t) vs. a naive baseline. Returns `dict` with RMSE values. |

### `src/baselines.py` — competing models

`fit_gmm`, `fit_kde`, `fit_parametric` (log-normal / gamma / Weibull / generalized Pareto), `compare_models`, `cluster_kmeans`, `cluster_dbscan`, `compare_clustering`. Each returns fitted objects plus an RMSE-on-histogram metric for the comparison in §5.3 of the paper.

### `src/entropy.py` — maximum-entropy justification

`shannon_entropy`, `maxent_density`, `verify_maxent`, `effective_dimension(alpha) -> alpha + 1`, and `lagrangian_derivation_text()` (the symbolic derivation reproduced in §4).

### `src/anomaly.py` — applications

`fit_reference_distribution`, `anomaly_scores`, `detect_anomalies` (KS-based, ~1% flagging at q = 0.99), `segment_clients`, `temperature_label_from_beta` (cold / cool / warm / hot segmentation).

---

## Installation

Requires **Python ≥ 3.10**.

```bash
git clone https://github.com/Andrew97422/project-nir-itmo.git
cd project-nir-itmo
pip install -r requirements.txt
```

Dependencies: [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/), [SciPy](https://scipy.org/), [Matplotlib](https://matplotlib.org/), [seaborn](https://seaborn.pydata.org/), [statsmodels](https://www.statsmodels.org/), [scikit-learn](https://scikit-learn.org/), [Jupyter](https://jupyter.org/).

### Data

The transaction datasets are **not** included (they are private banking data). Place the CSV files under [`data/`](data):

| File | Clients | Period | Transactions |
|---|---|---|---|
| `dataset10k.csv` (Dataset 1) | 10,000 | Jan 2018 – Aug 2022 | 19.3M |
| `dataset34k.csv` (Dataset 2) | 34,000 | May 2017 – Jan 2019 | 9.8M |

Each row is one transaction with a client id, date, amount, and MCC code. After filtering to the three value categories, Dataset 1 retains ~17.1M transactions and Dataset 2 ~8.1M across 30,762 diversified clients. Without the data, the code still imports and the module self-tests (synthetic data, for testing only) run via `python -m src.data_schema`.

---

## Repository layout

```
.
├── src/                     # Library code (see API above)
├── notebooks/               # Reproducible analysis, run in order:
│   ├── 01_new_data_eda.ipynb            # Exploratory data analysis
│   ├── 02_all_datasets_overview.ipynb   # Dataset summary (Table I)
│   ├── 03_baseline_comparison.ipynb     # §5.1–5.3 fits & baselines
│   ├── 04_beta_dynamics.ipynb           # §5.4 β(t) time-series analysis
│   ├── 05_entropy_analysis.ipynb        # §4 entropy derivation & d_eff
│   ├── 06_anomaly_segmentation.ipynb    # §7 applications
│   └── 90_paper_figures.ipynb           # Regenerate all paper figures
├── figures/                 # Generated figures used in the paper
├── article_revised.md       # The full paper (Markdown)
├── conference-art-revised.docx          # The full paper (Word)
├── response_to_reviewers.md # Point-by-point response to reviewers
└── requirements.txt
```

To reproduce the paper end-to-end: run notebooks `01` → `06`, then `90` (in JupyterLab, *Kernel → Restart & Run All*).

---

## Key results

- The modified MB distribution fits population activity with **RMSE 0.0155** on a representative date (KS p = 0.59, *not* rejected), versus **0.0244** for the classical form (KS p = 0.007, rejected) — a 36.5% improvement with only **four parameters**.
- It matches non-parametric KDE (RMSE 0.0120) and GMM (0.0127) to within ≈0.001 RMSE while using orders of magnitude fewer parameters and remaining fully interpretable (§5.3).
- The mean shape exponent **α ≈ 2.32** implies a non-integer effective dimensionality **d_eff ≈ 3.32**, between the classical 3-D case and a 4-D distribution.
- The temperature parameter **β(t)** is stationary (ADF −9.36, p < 10⁻⁴), inversely correlated with population activity (ρ ≈ −0.32, p ≈ 0.007), shifts predictably around calendar events (New Year +24.7%, summer −9.0%), and is **forecastable** via ARIMA (≈14% lower RMSE than a naive baseline).

Full details, tables, and figures are in [`article_revised.md`](article_revised.md).

---

## Citation

If you use this work, please cite:

> A. Kovantsev and A. Cherkasskaya, *Multiscale Modeling of Consumer Activity via a Modified Maxwell–Boltzmann Distribution*, ITMO University, 2025.

---

## Presentation
Is here:
[https://docs.google.com/presentation/d/1bI4OWzxjS2cGWCLc1zEDrLR3FyrHSt8p0XT-CLiuGlg/edit?usp=sharing]

## Authors

- **Anton Kovantsev** — ITMO University, Saint Petersburg, Russia
- **Andrei Nosov** — ITMO University, Saint Petersburg, Russia

## License

Released under the [MIT License](LICENSE).
