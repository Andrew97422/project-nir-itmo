import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, minimize
from scipy.stats import ks_2samp, wasserstein_distance
from data import inflation_datasets
import seaborn as sns # type: ignore
import matplotlib.pyplot as plt


# Returns inflation data for the specified dataset.
def get_inflation_data(dataset_id):
    if dataset_id not in inflation_datasets:
        raise ValueError(f"Dataset with id '{dataset_id}' not found.")
    
    inflation_data = inflation_datasets[dataset_id]
    df = pd.DataFrame(inflation_data)
    df["Date"] = pd.to_datetime(df["Date"], format="%m.%Y")
    return df


# Calculating consumption activity
def consumer_acticity(x):
    """Calculates euclidian norm ||s,s,sr|| in value space"""
    return np.linalg.norm(x)


# Models definition
# Classical Maxwell-Bolzman distribution
def clas_maxwell_boltzmann(x, B, beta):
    x_adj = x
    epsilon = 1e-10
    x_adj = np.clip(x_adj, epsilon, None)
    return B * (x_adj**2) * np.exp(-beta * x_adj**2)


# Modified Maxwell-Bolzman distribution
def mod_maxwell_boltzmann(x, B, beta, x0, alpha):
    x_adj = x - x0
    epsilon = 1e-10
    x_adj = np.clip(x_adj, epsilon, None)
    return B * (x_adj**alpha) * np.exp(-beta * x_adj**2)


# Computes the negative log-likelihood for a given set of parameters (params) and observed data (x_data, y_data)
def neg_log_likelihood(params, x_data, y_data):
    B, beta, x0, alpha = params
    y_model = mod_maxwell_boltzmann(x_data, B, beta, x0, alpha)
    y_model = np.clip(y_model, 1e-10, None) 
    log_likelihood = -np.sum(y_data * np.log(y_model / np.sum(y_model)))
    return log_likelihood


# Normalizes the fitted curve (y_fit) to match the scale of the observed data (y_data).
def normalize_curve(y_fit, y_data):
    y_fit *= max(y_data) / max(y_fit)
    return y_fit


# Computes quality metrics for comparing empirical data and the model
def compute_metrics(x_empirical, y_empirical, y_model):
    """
    Parameters:
    x_empirical (array-like): Empirical values ​​on the X-axis (e.g., histogram bin edges).
    y_empirical (array-like): Empirical values ​​on the Y-axis (e.g., histogram normalized frequencies).
    y_model (array-like): Values ​​predicted by the model, corresponding to the same X-bins.

    Returns:
    dict: A dictionary with the computed metrics: Root Mean Squared Error, Kolmogorov-Smirnov statistic,
    p-value for the test Kolmogorov-Smirnov, Wasserstein distance.
    """
    rmse = np.sqrt(np.mean((y_empirical - y_model) ** 2))
    ks_stat, ks_p = ks_2samp(x_empirical, y_model)
    wass = wasserstein_distance(x_empirical, y_model)
    return {'rmse': rmse, 'ks_stat': ks_stat, 'ks_p': ks_p, 'wass': wass}


# Calculation of theoretical distribution
def evaluate_fit(x_data, y_data, model_type, params):
    if model_type == 'modified':
        y_fit = mod_maxwell_boltzmann(x_data, *params)
    elif model_type == 'classical':
        y_fit = clas_maxwell_boltzmann(x_data, *params)
    else:
        raise ValueError("Invalid model_type")

    y_fit = normalize_curve(y_fit, y_data)
    ks_stat, ks_pvalue = ks_2samp(y_data, y_fit)
    wasserstein = wasserstein_distance(y_data, y_fit)
    return ks_stat, ks_pvalue, wasserstein


# Parameter bounds for the modified Maxwell-Boltzmann model.
#   params order: [B, beta, x0, alpha]
# beta in [0, 1], alpha in [1.5, 3.5] follow the original article and bound the
# distribution to a physically meaningful shape.
#
# x0 is the ACTIVITY THRESHOLD. Rather than being treated as a free parameter
# (which makes it jointly degenerate with alpha: the optimizer trades x0 against
# alpha and drives alpha to a boundary), x0 is FIXED to the smallest observed
# activity, x0 = min(x_data). This is the physically correct, data-driven
# threshold: the shifted density f(x) = B*(x-x0)^alpha*exp(-beta*(x-x0)^2) is
# defined only for x > x0, and no activity below min(x_data) is ever observed.
# Fixing x0 = min(x) removes the (x0, alpha) degeneracy, requires no tunable
# multiplier, and leaves only (B, beta, alpha) to be estimated. B is a pure
# normalization constant; the shape parameters are beta and alpha.
# X0_FRACTION places the threshold strictly below the minimum so that the
# smallest data point still satisfies x > x0 (avoids a zero base for (x-x0)^alpha).
X0_FRACTION = 0.999
# Bounds for the FREE parameters when x0 is fixed: [B, beta, alpha].
MODIFIED_FREE_BOUNDS = [(1e-6, None), (0.0, 1.0), (1.5, 3.5)]
# Full-vector bounds kept for backward compatibility (params order [B,beta,x0,alpha]).
MODIFIED_BOUNDS = [(1e-6, None), (0.0, 1.0), (0.0, 2.0), (1.5, 3.5)]
CLASSICAL_BOUNDS = [(1e-6, None), (1e-6, None)]


def fixed_x0(x_data):
    """Return the fixed activity threshold x0 = X0_FRACTION * min(x_data).

    The threshold is set just below the smallest observed activity so the
    shifted distribution (defined on x > x0) covers all data points. Falls back
    to 0.0 only if the data are degenerate/unavailable.
    """
    import numpy as _np
    x_arr = _np.asarray(x_data, dtype=float)
    finite = x_arr[_np.isfinite(x_arr)]
    if finite.size == 0:
        return 0.0
    x0 = float(finite.min()) * X0_FRACTION
    if not _np.isfinite(x0) or x0 < 0:
        x0 = 0.0
    return x0


# Builds a set of starting points spanning the parameter ranges so that the
# optimizer does not get trapped in a single local minimum (multi-start).
def _starting_points(model_type):
    if model_type == 'modified':
        # Multi-start grid over the FREE parameters [B, beta, alpha].
        # x0 is fixed (= min(x_data)) and is NOT optimized, so it is absent here.
        return [
            [0.1, 0.1, 2.0],
            [0.1, 0.3, 2.0],
            [0.1, 0.5, 2.5],
            [0.1, 0.2, 3.0],
            [0.5, 0.1, 1.5],
            [0.5, 0.5, 3.5],
            [1.0, 0.3, 2.6],
        ]
    else:
        return [
            [0.1, 0.1],
            [0.1, 0.5],
            [0.5, 0.1],
            [1.0, 0.3],
        ]


# Fits a model to data using one of two methods: MLE or MLS.
# Uses multiple starting points and keeps the best fit (lowest loss) to
# mitigate convergence to a local minimum, as described in the original article.
# Returns the optimal parameters for the model based on the chosen method.
def fit_methods(x_data, y_data, method, model_type='modified'):
    """Fit a model to data via MLE or MLS with multi-start.

    For the modified model, x0 is FIXED to min(x_data) (see `fixed_x0`) and only
    [B, beta, alpha] are optimized. The returned vector is always the full
    [B, beta, x0, alpha] (params order) so downstream code is unchanged.
    For the classical model, [B, beta] are optimized as before.
    """
    if model_type == 'modified':
        # Fix the threshold x0 = min(x_data); fit only the free params [B,beta,alpha].
        x0 = fixed_x0(x_data)
        bounds = MODIFIED_FREE_BOUNDS

        def model_func(x, B, beta, alpha):
            return mod_maxwell_boltzmann(x, B, beta, x0, alpha)
    elif model_type == 'classical':
        x0 = None
        bounds = CLASSICAL_BOUNDS
        model_func = clas_maxwell_boltzmann
    else:
        raise ValueError("Invalid model_type")

    starts = _starting_points(model_type)
    n_free = len(bounds)

    if method == 'mle':
        if model_type == 'modified':
            def neg_ll(free):
                B, beta, alpha = free
                return neg_log_likelihood([B, beta, x0, alpha], x_data, y_data)
        else:
            def neg_ll(free):
                y_model = clas_maxwell_boltzmann(x_data, *free)
                y_model = np.clip(y_model, 1e-10, None)
                return -np.sum(y_data * np.log(y_model / np.sum(y_model)))

        best_free = None
        best_loss = np.inf
        for p0 in starts:
            try:
                result = minimize(neg_ll, p0, method='L-BFGS-B', bounds=bounds)
            except Exception:
                continue
            if result.success or np.isfinite(result.fun):
                if result.fun < best_loss:
                    best_loss = result.fun
                    best_free = result.x
        free_params = best_free if best_free is not None else [np.nan] * n_free

    elif method == 'mls':
        lower = [b[0] if b[0] is not None else -np.inf for b in bounds]
        upper = [b[1] if b[1] is not None else np.inf for b in bounds]
        best_free = None
        best_loss = np.inf
        for p0 in starts:
            # Clip the starting point inside the bounds for curve_fit.
            p0c = [min(max(v, lo), hi) for v, lo, hi in zip(p0, lower, upper)]
            try:
                cand, _ = curve_fit(
                    model_func, x_data, y_data,
                    p0=p0c, bounds=(lower, upper), maxfev=5000,
                )
                y_pred = model_func(x_data, *cand)
                loss = np.sum((np.asarray(y_data) - y_pred) ** 2)
            except (RuntimeError, ValueError):
                continue
            if np.isfinite(loss) and loss < best_loss:
                best_loss = loss
                best_free = cand
        free_params = best_free if best_free is not None else [np.nan] * n_free
    else:
        raise ValueError("Invalid method")

    # Reassemble full parameter vector in the canonical order.
    if model_type == 'modified':
        if np.any(np.isnan(free_params)):
            return [np.nan, np.nan, x0, np.nan]
        B, beta, alpha = free_params
        return [B, beta, x0, alpha]
    else:
        return free_params



# Computes RMSE
def compute_rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

# Process data for a single date
"""
    Parameters:
    individual (pd.DataFrame): The original data with a multi-index ['date', 'client'].
    date (str): The date to process.
    model_type (str): The model type ('modified' or 'classical').

    Returns:
    pd.DataFrame: A DataFrame with the results for the given date.
"""
def calc_distr_params(individual, date, model_type='modified'):
    try:
        data = individual.loc[date]
    except KeyError:
        print(f"Date {date} is missing.")
        return pd.DataFrame()

    b = data.apply(lambda x: consumer_acticity(x), axis=1)

    if b.empty or b.isna().all():
        print(f"The data is empty or contains only NaN for {date}")
        return pd.DataFrame()

    try:
        b = b.value_counts(bins=30, normalize=True)
    except ValueError as e:
        print(f"Error creating histogram for {date}: {e}")
        return pd.DataFrame()

    x_data = np.array([(edge.left + edge.right) / 2 for edge in b.index])
    y_data = np.array(b.values)
    y_data = y_data / np.sum(y_data)

    results = []

    for method in ['mle', 'mls']:
        try:
            params = fit_methods(x_data, y_data, method=method, model_type=model_type)
            if np.isnan(params).any():
                continue
            ks, p, wd = evaluate_fit(x_data, y_data, model_type, params)

            if model_type == 'modified':
                B, beta, x0, alpha = params
            else:
                B, beta = params
                x0, alpha = None, None

            y_pred = mod_maxwell_boltzmann(x_data, *params) if model_type == 'modified' \
                else clas_maxwell_boltzmann(x_data, *params)
            rmse = compute_rmse(y_data, y_pred)

            results.append([date, B, beta, x0, alpha, method, ks, p, wd, rmse])
        except Exception as e:
            print(f"Error while fitting {method.upper()} for {date}: {e}")

    columns = ['date', 'B', 'beta', 'x0', 'alpha', 'method', 'ks_statistic', 'p_value', 'wasserstein_distance', 'rmse']
    return pd.DataFrame(results, columns=columns)




# Creates graphs for each metric
def plot_metric_distributions(results_df):
    required_columns = {'p_value', 'rmse', 'wasserstein_distance'}
    if not required_columns.issubset(results_df.columns):
        raise ValueError(f"DataFrame must contain the following columns: {required_columns}")
    
    grouped_p_value = results_df.groupby('method')['p_value']
    grouped_rmse = results_df.groupby('method')['rmse']
    grouped_wasserstein = results_df.groupby('method')['wasserstein_distance']
    
    metrics = {
        'p_value': grouped_p_value,
        'rmse': grouped_rmse,
        'wasserstein_distance': grouped_wasserstein
    }
    
    for metric_name, grouped_data in metrics.items():
        fig, axes = plt.subplots(len(grouped_data), 1, figsize=(10, 6 * len(grouped_data)), sharex=True)
        
        if len(grouped_data) == 1: 
            axes = [axes]
        
        for ax, (method, data) in zip(axes, grouped_data):
            mean_value = data.mean()
            std_dev = data.std()
            
            sns.histplot(data, kde=True, bins=30, color='blue', alpha=0.6, ax=ax, label=f'{method} distribution')
            
            ax.axvline(mean_value, color='red', linestyle='--', linewidth=2, label=f'Mean = {mean_value:.4f}')
            ax.tick_params(axis='both', which='major', labelsize=18)
            ax.fill_between(
                np.linspace(data.min(), data.max(), 100),
                0,
                ax.get_ylim()[1],
                where=(np.linspace(data.min(), data.max(), 100) >= mean_value - std_dev) &
                      (np.linspace(data.min(), data.max(), 100) <= mean_value + std_dev),
                color='green', alpha=0.2, label=f'Mean ± StdDev'
            )
            
            ax.set_title(f'Distribution of {metric_name.replace("_", " ").capitalize()} ({method.capitalize()})', fontsize=20)
            ax.set_xlabel(metric_name.replace("_", " ").capitalize(), fontsize=20)
            ax.set_ylabel('Frequency', fontsize=20)
            ax.legend(fontsize=20)
            ax.grid(True, linestyle='--', alpha=0.6)
            
            
            if metric_name == 'rmse':
                ax.set_xlim(0, 0.15)
        
        plt.tight_layout()
        plt.show()


# Analyses the results
def analyze_results(results_df):
    summary = results_df.groupby('method').agg({
        'ks_statistic': ['mean', 'std'],
        'p_value': ['mean', 'std'],
        'wasserstein_distance': ['mean', 'std'],
        'rmse': ['mean', 'std']
    }).reset_index()

    summary.columns = [
        'method',
        'ks_statistic_mean', 'ks_statistic_std',
        'p_value_mean', 'p_value_std',
        'wasserstein_distance_mean', 'wasserstein_distance_std',
        'rmse_mean', 'rmse_std'
    ]
    summary['ks_statistic_variation'] = summary['ks_statistic_std'] / summary['ks_statistic_mean']
    summary['p_value_variation'] = summary['p_value_std'] / summary['p_value_mean']
    summary['wasserstein_distance_variation'] = summary['wasserstein_distance_std'] / summary['wasserstein_distance_mean']
    summary['rmse_variation'] = summary['rmse_std'] / summary['rmse_mean']
    return summary