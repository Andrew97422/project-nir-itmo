# Direction: Baseline Comparisons

## Priority: CRITICAL (required by all 3 reviewers)

## Goal
Compare the modified Maxwell-Boltzmann (MB) distribution against standard statistical and ML models for describing consumer activity distributions.

## Baselines to Implement

### 1. Gaussian Mixture Model (GMM)
- **Why**: Most natural competitor. Also parametric, also captures multi-modal distributions.
- **How**: Fit GMM with 2–6 components to activity values x. Use BIC/AIC for component selection.
- **Compare**: Log-likelihood, KS test, Wasserstein, RMSE vs our model.
- **Expected outcome**: GMM will fit well (more parameters = more flexibility) but with worse interpretability. Our 4 params vs GMM's 3K+2 params.
- **Library**: `sklearn.mixture.GaussianMixture`

### 2. Kernel Density Estimation (KDE)
- **Why**: Non-parametric gold standard. Shows the "ceiling" of how well any method can fit.
- **How**: Gaussian KDE with bandwidth selection (Scott's rule, Silverman, cross-validation).
- **Compare**: Same metrics. KDE should be best on fit, but has no parameters = no interpretation.
- **Library**: `scipy.stats.gaussian_kde` or `sklearn.neighbors.KernelDensity`

### 3. Standard Parametric Distributions
- **Why**: Shows that MB is better than "obvious" choices from finance/statistics.
- **Candidates**:
  - Log-normal (standard for financial data)
  - Gamma distribution
  - Weibull distribution
  - Generalized Pareto (for tail behavior)
- **How**: MLE fit for each, compare metrics.
- **Library**: `scipy.stats` (lognorm, gamma, weibull_min, genpareto)

### 4. Classical (unmodified) Maxwell-Boltzmann
- **Why**: Already in the paper, but need formal comparison table.
- **How**: Already implemented in `model.py`

## Comparison Framework

For each date in the dataset:
1. Compute activity histogram (30 bins)
2. Fit all models
3. Compute: RMSE, KS p-value, Wasserstein distance, AIC/BIC where applicable
4. Record number of free parameters

Aggregate across all dates: mean ± std of each metric.

## Key Arguments to Make

| Criterion | Modified MB | GMM | KDE | Log-normal |
|-----------|------------|-----|-----|------------|
| Fit quality | Good | Best | Best | OK |
| # Parameters | 4 | 3K+2 | bandwidth | 2 |
| Interpretability | High (β=temperature) | Low | None | Low |
| Theoretical basis | Uniqueness theorem | None | Non-parametric | Empirical |
| Micro→macro | Yes | No | No | No |
| Forecasting β(t) | Yes | No | No | No |

## Implementation Plan

```python
# src/baselines.py — skeleton

def fit_gmm(x_data, n_components_range=(2,7)):
    """Fit GMM, select best n_components via BIC"""
    ...

def fit_kde(x_data, bandwidths=None):
    """Fit KDE with bandwidth selection"""
    ...

def fit_parametric(x_data, distribution='lognorm'):
    """Fit standard scipy distribution via MLE"""
    ...

def compare_all(x_data, y_data):
    """Fit all models, return comparison DataFrame"""
    ...
```

## Notebook: `notebooks/02_baseline_comparison.ipynb`
