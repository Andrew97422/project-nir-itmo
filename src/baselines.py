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
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from typing import Callable, Dict, List, Optional, Tuple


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
    """
    Fit a scipy.stats continuous distribution via MLE. x must be positive.

    Supported distributions include the heavy-tailed families commonly used in
    finance: 'lognorm', 'gamma', 'weibull_min' and 'genpareto' (Generalized
    Pareto, useful for the tail behaviour of consumer activity).
    """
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
    for dist_name in ("lognorm", "gamma", "weibull_min", "genpareto"):
        try:
            f = fit_parametric(x_values, dist_name)
            fits[f["name"]] = f
        except Exception:
            # Some distributions can fail to converge on degenerate data.
            continue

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


# ─────────────────────────────────────────────────────────────────────────────
# Clustering baselines (reviewer Issue 1, item 4)
# ─────────────────────────────────────────────────────────────────────────────
#
# Reviewers asked us to compare against standard clustering on the raw value
# vectors (s, so, sr). The argument the paper makes: clustering produces a
# *discrete* partition of clients, whereas the modified Maxwell-Boltzmann model
# captures the *continuous* micro→macro transition with interpretable
# parameters. These helpers quantify what clustering does and does not provide.

def cluster_kmeans(
    state_vectors: np.ndarray,
    n_clusters_range: Tuple[int, int] = (2, 8),
    random_state: int = 42,
) -> Dict:
    """
    K-means on raw (s, so, sr) state vectors; pick k by silhouette score.

    Parameters
    ----------
    state_vectors : (N, 3) array of per-client (s, so, sr) coordinates.

    Returns
    -------
    dict with keys: name, model, labels, n_clusters, silhouette, inertia,
    n_params (= k * d for centroids).
    """
    X = np.asarray(state_vectors, dtype=float)
    best = None
    for k in range(n_clusters_range[0], n_clusters_range[1] + 1):
        if k >= len(X):
            break
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X)
        if len(set(labels)) < 2:
            continue
        sil = silhouette_score(X, labels)
        if best is None or sil > best["silhouette"]:
            best = {
                "name": f"KMeans (k={k})",
                "model": km,
                "labels": labels,
                "n_clusters": k,
                "silhouette": float(sil),
                "inertia": float(km.inertia_),
                "n_params": int(k * X.shape[1]),
            }
    if best is None:  # fallback for degenerate input
        km = KMeans(n_clusters=2, random_state=random_state, n_init=10).fit(X)
        best = {
            "name": "KMeans (k=2)",
            "model": km,
            "labels": km.labels_,
            "n_clusters": 2,
            "silhouette": float("nan"),
            "inertia": float(km.inertia_),
            "n_params": int(2 * X.shape[1]),
        }
    return best


def cluster_dbscan(
    state_vectors: np.ndarray,
    eps: float = 0.5,
    min_samples: int = 10,
) -> Dict:
    """
    DBSCAN on raw (s, so, sr) state vectors (density-based, finds noise points).

    Returns dict with labels, n_clusters (excluding noise), n_noise, silhouette.
    """
    X = np.asarray(state_vectors, dtype=float)
    db = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
    labels = db.labels_
    mask = labels != -1
    n_clusters = len(set(labels[mask])) if mask.any() else 0
    n_noise = int((labels == -1).sum())
    sil = float("nan")
    if n_clusters >= 2 and mask.sum() > n_clusters:
        try:
            sil = float(silhouette_score(X[mask], labels[mask]))
        except Exception:
            sil = float("nan")
    return {
        "name": f"DBSCAN (eps={eps}, min={min_samples})",
        "model": db,
        "labels": labels,
        "n_clusters": int(n_clusters),
        "n_noise": n_noise,
        "silhouette": sil,
        "n_params": None,  # non-parametric in the relevant sense
    }


def compare_clustering(
    state_vectors: np.ndarray,
    activity_x: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Summarize clustering baselines for the paper's comparison table.

    Returns a DataFrame with one row per clustering method and columns
    describing what it produces (n_clusters, silhouette, interpretability).
    This is intentionally qualitative: the point is that clustering yields a
    discrete partition with no closed-form density and no micro→macro law,
    unlike the modified Maxwell-Boltzmann distribution.
    """
    km = cluster_kmeans(state_vectors)
    db = cluster_dbscan(state_vectors)
    rows = [
        {
            "method": km["name"],
            "n_clusters": km["n_clusters"],
            "silhouette": km["silhouette"],
            "continuous_density": False,
            "interpretable_params": "centroids only",
            "micro_to_macro": False,
        },
        {
            "method": db["name"],
            "n_clusters": db["n_clusters"],
            "silhouette": db["silhouette"],
            "continuous_density": False,
            "interpretable_params": "none (density-based)",
            "micro_to_macro": False,
        },
        {
            "method": "Modified Maxwell-Boltzmann",
            "n_clusters": np.nan,
            "silhouette": np.nan,
            "continuous_density": True,
            "interpretable_params": "B, beta, x0, alpha",
            "micro_to_macro": True,
        },
    ]
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Self-test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import data_schema as ds

    print("Smoke test: baselines on synthetic data")
    cfg = ds.SyntheticConfig(n_clients=600, start="2019-01-01", end="2019-04-30", seed=7)
    ind = ds.make_synthetic_individual(cfg, deflate=False)
    dates = ind.index.get_level_values("date").unique()
    d = str(dates[len(dates) // 2].date())

    day = ind.loc[d]
    x = np.linalg.norm(day[list(ds.AXIS_COLS)].to_numpy(), axis=1)
    hist = pd.Series(x).value_counts(bins=30, normalize=True).sort_index()
    x_bins = np.array([(i.left + i.right) / 2 for i in hist.index])
    y_emp = hist.values / hist.values.sum()

    print(f"\nDate {d}: {len(x)} clients")
    tbl = compare_models(x, x_bins, y_emp)
    print("\nDistribution comparison (sorted by BIC):")
    print(tbl[["model", "rmse", "wasserstein", "bic", "n_params"]].to_string(index=False))

    print("\nClustering comparison on (s, so, sr):")
    states = day[list(ds.AXIS_COLS)].to_numpy()
    print(compare_clustering(states, x).to_string(index=False))
    print("\nOK")
