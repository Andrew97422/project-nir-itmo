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
# x0 is the ACTIVITY THRESHOLD: it must lie strictly below the smallest observed
# activity x (otherwise (x - x0) goes negative and the density is undefined).
# Because activity x is the Euclidean norm of log10-coordinates (Eq. 1-2), x is
# typically in the 4-7 range, NOT 0-2. A fixed x0 in [0, 2] is therefore on the
# wrong scale and forces the optimizer to a non-physical corner. We make the x0
# upper bound ADAPTIVE to the data via `modified_bounds(x_data)` below.
# X0_UPPER_FRACTION: x0 may range up to this fraction of min(x_data), keeping the
# threshold just below the lowest observed activity.
X0_UPPER_FRACTION = 0.999
# Fallback bounds (used only if x_data is unavailable); x0 upper kept loose.
MODIFIED_BOUNDS = [(1e-6, None), (0.0, 1.0), (0.0, 2.0), (1.5, 3.5)]
CLASSICAL_BOUNDS = [(1e-6, None), (1e-6, None)]


def modified_bounds(x_data):
    """Return data-adaptive bounds for the modified MB model.

    The x0 (threshold) upper bound is set to X0_UPPER_FRACTION * min(x_data) so
    that the threshold sits just below the smallest observed activity, which is
    the physically correct constraint for a shifted distribution defined on
    x > x0. beta and alpha bounds are unchanged.
    """
    import numpy as _np
    x_arr = _np.asarray(x_data, dtype=float)
    finite = x_arr[_np.isfinite(x_arr)]
    if finite.size == 0:
        x0_hi = 2.0
    else:
        x0_hi = float(finite.min()) * X0_UPPER_FRACTION
        if not _np.isfinite(x0_hi) or x0_hi <= 0:
            x0_hi = 2.0
    return [(1e-6, None), (0.0, 1.0), (0.0, x0_hi), (1.5, 3.5)]


# Builds a set of starting points spanning the parameter ranges so that the
# optimizer does not get trapped in a single local minimum (multi-start).
def _starting_points(model_type):
    if model_type == 'modified':
        # Grid over the physically meaningful ranges from the article.
        return [
            [0.1, 0.1, 0.0, 2.0],
            [0.1, 0.3, 0.5, 2.0],
            [0.1, 0.5, 1.0, 2.5],
            [0.1, 0.2, 1.5, 3.0],
            [0.5, 0.1, 0.0, 1.5],
            [0.5, 0.5, 1.0, 3.5],
            [1.0, 0.3, 0.5, 2.6],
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
    if model_type == 'modified':
        # Data-adaptive bounds: x0 upper edge tracks min(x_data) (see
        # modified_bounds docstring). Falls back to fixed MODIFIED_BOUNDS only
        # if the data are degenerate.
        bounds = modified_bounds(x_data)
        model_func = mod_maxwell_boltzmann
    elif model_type == 'classical':
        bounds = CLASSICAL_BOUNDS
        model_func = clas_maxwell_boltzmann
    else:
        raise ValueError("Invalid model_type")

    starts = _starting_points(model_type)
    n_params = len(bounds)

    # Clip multi-start seeds inside the (possibly adaptive) bounds so the x0
    # starting values respect the data-driven upper edge.
    if model_type == 'modified':
        x0_hi = bounds[2][1]
        starts = [
            [s[0], s[1], min(s[2], x0_hi), s[3]] for s in starts
        ]
        # Add a seed near the threshold edge to help convergence there.
        starts.append([0.5, 0.5, x0_hi * 0.9, 2.0])

    if method == 'mle':
        if model_type == 'modified':
            def neg_ll(params):
                return neg_log_likelihood(params, x_data, y_data)
        else:
            def neg_ll(params):
                y_model = clas_maxwell_boltzmann(x_data, *params)
                y_model = np.clip(y_model, 1e-10, None)
                return -np.sum(y_data * np.log(y_model / np.sum(y_model)))

        best_params = None
        best_loss = np.inf
        for p0 in starts:
            try:
                result = minimize(neg_ll, p0, method='L-BFGS-B', bounds=bounds)
            except Exception:
                continue
            if result.success or np.isfinite(result.fun):
                if result.fun < best_loss:
                    best_loss = result.fun
                    best_params = result.x
        params = best_params if best_params is not None else [np.nan] * n_params

    elif method == 'mls':
        lower = [b[0] if b[0] is not None else -np.inf for b in bounds]
        upper = [b[1] if b[1] is not None else np.inf for b in bounds]
        best_params = None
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
                best_params = cand
        params = best_params if best_params is not None else [np.nan] * n_params
    else:
        raise ValueError("Invalid method")

    return params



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