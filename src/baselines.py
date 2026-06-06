"""
baselines.py — Baseline models for comparison with modified Maxwell-Boltzmann.

Implements: GMM, KDE, standard parametric distributions (log-normal, gamma, Weibull).
All fitters return a dict with a common shape so they can be compared uniformly.
Used in notebook 03_baseline_comparison.ipynb.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KernelDensity
from typing import Callable, Dict, Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Fitters
# ─────────────────────────────────────────────────────────────────────────────

def fit_gmm(
    x_values: np.ndarray,
    n_components_range: Tuple[int, int] = (2, 7),
    random_state: int = 42,
) -> Dict:
    """Fit GMM; pick best n_components by BIC."""
    X = x_values.reshape(-1, 1)
    best_bic = np.inf
    best_model: Optional[GaussianMixture] = None

    for n in range(n_components_range[0], n_components_range[1] + 1):
        gmm = GaussianMixture(n_components=n, random_state=random_state, max_iter=300)
        gmm.fit(X)
        bic = gmm.bic(X)
        if bic < best_bic:
            best_bic = bic
            best_model = gmm

    assert best_model is not None
    n = best_model.n_components
    return {
        "name": f"GMM (n={n})",
        "model": best_model,
        "n_params": 3 * n - 1,  # means + vars + (weights-1)
        "log_likelihood": best_model.score(X) * len(X),
        "pdf": lambda x, m=best_model: np.exp(m.score_samples(np.asarray(x).reshape(-1, 1))),
    }


def fit_kde(
    x_values: np.ndarray,
    bandwidth: Optional[float] = None,
) -> Dict:
    """Fit Gaussian KDE (Scott's rule if bandwidth is None)."""
    X = x_values.reshape(-1, 1)
    if bandwidth is None:
        bandwidth = 1.06 * float(np.std(x_values)) * len(x_values) ** (-1 / 5)

    kde = KernelDensity(kernel="gaussian", bandwidth=bandwidth)
    kde.fit(X)

    # KDE is non-parametric; effective # of params ≈ sample size — AIC/BIC not meaningful.
    return {
        "name": f"KDE (h={bandwidth:.3f})",
        "model": kde,
        "n_params": len(x_values),
        "log_likelihood": kde.score(X) * len(X),
        "pdf": lambda x, m=kde: np.exp(m.score_samples(np.asarray(x).reshape(-1, 1))),
    }


def fit_parametric(
    x_values: np.ndarray,
    distribution: str = "lognorm",
) -> Dict:
    """Fit a scipy.stats continuous distribution via MLE. x must be positive."""
    dist = getattr(stats, distribution)
    x_pos = x_values[x_values > 0]
    params = dist.fit(x_pos)
    log_lik = float(np.sum(dist.logpdf(x_pos, *params)))

    return {
        "name": distribution,
        "model": (distribution, params),
        "n_params": len(params),
        "log_likelihood": log_lik,
        "pdf": lambda x, d=dist, p=params: d.pdf(x, *p),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_on_histogram(
    x_bins: np.ndarray,
    y_empirical: np.ndarray,
    pdf: Callable[[np.ndarray], np.ndarray],
    log_likelihood: float,
    n_params: int,
    n_samples: int,
) -> Dict:
    """Compute fit metrics at histogram bin centers + information criteria."""
    y_model = np.asarray(pdf(x_bins))
    # Normalize both on the same support for RMSE/Wasserstein comparability.
    y_emp_n = y_empirical / (y_empirical.sum() + 1e-12)
    y_mod_n = y_model / (y_model.sum() + 1e-12)

    rmse = float(np.sqrt(np.mean((y_emp_n - y_mod_n) ** 2)))
    ks_stat, ks_p = ks_2samp(y_emp_n, y_mod_n)
    wass = float(wasserstein_distance(x_bins, x_bins, u_weights=y_emp_n, v_weights=y_mod_n))
    aic = 2 * n_params - 2 * log_likelihood
    bic = n_params * np.log(max(n_samples, 1)) - 2 * log_likelihood

    return {
        "rmse": rmse,
        "ks_stat": float(ks_stat),
        "ks_pvalue": float(ks_p),
        "wasserstein": wass,
        "aic": float(aic),
        "bic": float(bic),
        "log_likelihood": float(log_likelihood),
        "n_params": int(n_params),
    }


def compare_models(
    x_values: np.ndarray,
    x_bins: np.ndarray,
    y_empirical: np.ndarray,
    extra_models: Optional[Dict[str, Dict]] = None,
) -> pd.DataFrame:
    """
    Fit all baselines and return a comparison table.

    Parameters
    ----------
    x_values : raw per-client activity values.
    x_bins : histogram bin centers.
    y_empirical : normalized histogram heights at bin centers.
    extra_models : optional mapping {name -> fit-dict} to include externally
        fitted models (e.g. modified Maxwell-Boltzmann). The fit-dict must
        expose keys: 'pdf', 'log_likelihood', 'n_params'.

    Returns
    -------
    DataFrame sorted by BIC (ascending).
    """
    fits: Dict[str, Dict] = {}
    fits[fit_gmm(x_values)["name"]] = fit_gmm(x_values)
    fits[fit_kde(x_values)["name"]] = fit_kde(x_values)
    for dist_name in ("lognorm", "gamma", "weibull_min"):
        f = fit_parametric(x_values, dist_name)
        fits[f["name"]] = f

    if extra_models:
        fits.update(extra_models)

    rows = []
    for name, f in fits.items():
        metrics = evaluate_on_histogram(
            x_bins=x_bins,
            y_empirical=y_empirical,
            pdf=f["pdf"],
            log_likelihood=f["log_likelihood"],
            n_params=f["n_params"],
            n_samples=len(x_values),
        )
        rows.append({"model": name, **metrics})

    return pd.DataFrame(rows).sort_values("bic").reset_index(drop=True)
