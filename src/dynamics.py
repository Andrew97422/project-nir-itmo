"""
dynamics.py — Time-dynamics analysis of the temperature parameter β(t)

This module analyses how the inverse-temperature parameter β from the modified
Maxwell-Boltzmann consumer-activity model evolves over time.  β is treated as a
macro-indicator derivable from micro transaction data: it drops before holidays
(population "heats up" / spending spreads out) and spikes during crises
(population "cools down" / spending concentrates).

Main public API
---------------
compute_beta_series      – extract β(t) over a list of dates
stationarity_test        – Augmented Dickey-Fuller test on β(t)
correlate_beta_activity  – Pearson + Spearman ρ(β, total_activity)
detect_events            – annotate / compare mean β inside event windows
forecast_beta            – ARIMA + naive forecast with held-out evaluation
seasonal_decompose_beta  – STL seasonal decomposition wrapper

All functions are import-safe (no side effects on import).  Noisy warnings from
statsmodels / scipy are only suppressed inside the __main__ smoke-test block.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

# statsmodels imports — optional at module level so we degrade gracefully if
# the package is not installed, but in practice it is always present.
try:
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.tsa.seasonal import seasonal_decompose as _sm_seasonal_decompose
    from statsmodels.tsa.arima.model import ARIMA as _ARIMA
    _HAS_STATSMODELS = True
except ImportError:  # pragma: no cover
    _HAS_STATSMODELS = False

# Sibling modules (same src/ directory).
from model import calc_distr_params
from data_schema import activity_for_date, activity_series, AXIS_COLS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default event windows used by detect_events()
# ---------------------------------------------------------------------------

#: Canonical events the paper references.  Each entry maps an event name to a
#: list of (start, end) ISO date-string pairs (inclusive).
DEFAULT_EVENTS: Dict[str, List[Tuple[str, str]]] = {
    "new_year_peak": [
        ("2018-12-15", "2018-12-31"),
        ("2019-12-15", "2019-12-31"),
        ("2020-12-15", "2020-12-31"),
        ("2021-12-15", "2021-12-31"),
    ],
    "summer_dip": [
        ("2018-07-01", "2018-08-31"),
        ("2019-07-01", "2019-08-31"),
        ("2020-07-01", "2020-08-31"),
        ("2021-07-01", "2021-08-31"),
    ],
    "covid_lockdown": [
        ("2020-03-01", "2020-05-31"),
    ],
}


# ---------------------------------------------------------------------------
# 1. compute_beta_series
# ---------------------------------------------------------------------------

def compute_beta_series(
    individual: pd.DataFrame,
    dates: Optional[List[str]] = None,
    method: str = "mls",
    model_type: str = "modified",
) -> pd.DataFrame:
    """Compute the β(t) time series by fitting the model on each requested date.

    For every date the function calls ``model.calc_distr_params``, extracts the
    row corresponding to *method*, and records β alongside fit quality metrics
    and aggregate activity statistics.

    Parameters
    ----------
    individual : pd.DataFrame
        MultiIndex (date, client) frame with columns ('s', 'so', 'sr') —
        the canonical ``individual`` structure from data_schema.
    dates : list of str, optional
        ISO date strings to process.  Defaults to all unique dates present in
        ``individual``.
    method : {'mls', 'mle'}
        Fitting method used to extract parameters.
    model_type : {'modified', 'classical'}
        Model variant passed to ``calc_distr_params``.

    Returns
    -------
    pd.DataFrame
        Index : pd.DatetimeIndex (date)
        Columns : beta, x0, alpha, total_activity, n_clients, rmse, p_value
        Dates that fail (no data, fit diverged, etc.) are silently skipped.
    """
    # Determine which dates to process.
    all_dates = individual.index.get_level_values("date").unique()
    if dates is None:
        date_list = sorted(all_dates.strftime("%Y-%m-%d").tolist())
    else:
        date_list = sorted(dates)

    rows: List[dict] = []
    for date_str in date_list:
        try:
            fit_df = calc_distr_params(individual, date_str, model_type=model_type)
        except Exception as exc:
            logger.debug("calc_distr_params failed on %s: %s", date_str, exc)
            continue

        if fit_df.empty:
            continue

        # Select the requested method row.
        method_rows = fit_df[fit_df["method"] == method]
        if method_rows.empty:
            # Fall back to whatever method is available.
            method_rows = fit_df

        row = method_rows.iloc[0]

        # Aggregate activity for this date (sum of Euclidean norms ||s, so, sr||).
        act = activity_for_date(individual, date_str, min_clients=1)
        if act is None:
            # Fall back using the activity_series helper on the date slice.
            try:
                day_slice = individual.loc[date_str]
                act = np.linalg.norm(day_slice[list(AXIS_COLS)].to_numpy(), axis=1)
            except Exception:
                act = np.array([])

        total_act = float(np.sum(act)) if len(act) > 0 else np.nan
        n_clients = int(len(act)) if len(act) > 0 else 0

        rows.append(
            {
                "date": pd.Timestamp(date_str),
                "beta": float(row["beta"]),
                "x0": float(row["x0"]) if row.get("x0") is not None else np.nan,
                "alpha": float(row["alpha"]) if row.get("alpha") is not None else np.nan,
                "total_activity": total_act,
                "n_clients": n_clients,
                "rmse": float(row["rmse"]) if not pd.isna(row["rmse"]) else np.nan,
                "p_value": float(row["p_value"]) if not pd.isna(row["p_value"]) else np.nan,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=["beta", "x0", "alpha", "total_activity", "n_clients", "rmse", "p_value"]
        )

    result = pd.DataFrame(rows).set_index("date").sort_index()
    result.index = pd.DatetimeIndex(result.index, name="date")
    return result


# ---------------------------------------------------------------------------
# 2. stationarity_test
# ---------------------------------------------------------------------------

def stationarity_test(series: pd.Series) -> dict:
    """Run the Augmented Dickey-Fuller test on a time series.

    NaN values are dropped before the test is applied.

    Parameters
    ----------
    series : pd.Series
        Univariate numeric series (e.g. the 'beta' column of a beta_df).

    Returns
    -------
    dict with keys:
        adf_statistic  – float, ADF test statistic
        p_value        – float, MacKinnon approximate p-value
        n_lags         – int, number of lags used
        n_obs          – int, number of observations used
        critical_values– dict of 1%/5%/10% critical values
        is_stationary  – bool, True if p_value < 0.05
    """
    if not _HAS_STATSMODELS:
        raise ImportError("statsmodels is required for stationarity_test()")

    clean = series.dropna()
    if len(clean) < 8:
        return {
            "adf_statistic": np.nan,
            "p_value": np.nan,
            "n_lags": None,
            "n_obs": len(clean),
            "critical_values": {},
            "is_stationary": None,
        }

    adf_result = adfuller(clean, autolag="AIC")
    adf_stat, p_val, n_lags, n_obs, critical_vals = (
        adf_result[0],
        adf_result[1],
        adf_result[2],
        adf_result[3],
        adf_result[4],
    )
    return {
        "adf_statistic": float(adf_stat),
        "p_value": float(p_val),
        "n_lags": int(n_lags),
        "n_obs": int(n_obs),
        "critical_values": {k: float(v) for k, v in critical_vals.items()},
        "is_stationary": bool(p_val < 0.05),
    }


# ---------------------------------------------------------------------------
# 3. correlate_beta_activity
# ---------------------------------------------------------------------------

def correlate_beta_activity(beta_df: pd.DataFrame) -> dict:
    """Compute Pearson and Spearman correlations between β and total_activity.

    The paper reports ρ ≈ -0.57: higher aggregate activity corresponds to
    lower β (the distribution "heats up" / spreads out), consistent with
    the physical interpretation of β as an inverse temperature.

    Parameters
    ----------
    beta_df : pd.DataFrame
        DataFrame with at least 'beta' and 'total_activity' columns, as
        returned by ``compute_beta_series``.

    Returns
    -------
    dict with keys:
        pearson_r      – float
        pearson_p      – float
        spearman_r     – float
        spearman_p     – float
        n              – int, number of paired observations used
        note           – str, expected sign reminder for paper
    """
    required = {"beta", "total_activity"}
    if not required.issubset(beta_df.columns):
        raise ValueError(f"beta_df must have columns {required}")

    paired = beta_df[["beta", "total_activity"]].dropna()
    n = len(paired)
    if n < 3:
        return {
            "pearson_r": np.nan,
            "pearson_p": np.nan,
            "spearman_r": np.nan,
            "spearman_p": np.nan,
            "n": n,
            "note": "Insufficient data (<3 paired observations).",
        }

    pr, pp = pearsonr(paired["beta"], paired["total_activity"])
    sr, sp = spearmanr(paired["beta"], paired["total_activity"])

    return {
        "pearson_r": float(pr),
        "pearson_p": float(pp),
        "spearman_r": float(sr),
        "spearman_p": float(sp),
        "n": n,
        # Expected: negative correlation — the paper reports ρ ≈ -0.57.
        "note": (
            "Expected sign: negative (ρ ≈ -0.57 reported in paper). "
            "Higher total activity → lower β (hotter distribution)."
        ),
    }


# ---------------------------------------------------------------------------
# 4. detect_events
# ---------------------------------------------------------------------------

def detect_events(
    beta_df: pd.DataFrame,
    events: Optional[Dict[str, List[Tuple[str, str]]]] = None,
) -> pd.DataFrame:
    """Annotate known economic / calendar events and compare β inside vs outside.

    For each event window the function computes mean β inside the window and
    compares it with mean β outside the window, together with the difference
    and percentage change.

    Parameters
    ----------
    beta_df : pd.DataFrame
        DataFrame indexed by date with at least a 'beta' column.
    events : dict, optional
        Mapping of event_name → list of (start_iso, end_iso) tuples.
        Defaults to :data:`DEFAULT_EVENTS` (New Year peaks, summer dips,
        COVID lockdown).

    Returns
    -------
    pd.DataFrame
        Columns: event, start, end, mean_beta_inside, mean_beta_outside,
                 delta_beta, pct_change, n_inside, n_outside
        One row per (event, window) pair.  Events with no data in the window
        are omitted.
    """
    if events is None:
        events = DEFAULT_EVENTS

    if "beta" not in beta_df.columns:
        raise ValueError("beta_df must have a 'beta' column")

    beta_series = beta_df["beta"].dropna()
    if beta_series.empty:
        return pd.DataFrame()

    records: List[dict] = []
    for event_name, windows in events.items():
        for start_str, end_str in windows:
            start_ts = pd.Timestamp(start_str)
            end_ts = pd.Timestamp(end_str)

            inside_mask = (beta_series.index >= start_ts) & (beta_series.index <= end_ts)
            inside = beta_series[inside_mask]
            outside = beta_series[~inside_mask]

            if inside.empty:
                continue

            mean_in = float(inside.mean())
            mean_out = float(outside.mean()) if not outside.empty else np.nan
            delta = mean_in - mean_out if not np.isnan(mean_out) else np.nan
            pct = (delta / mean_out * 100) if (not np.isnan(delta) and mean_out != 0) else np.nan

            records.append(
                {
                    "event": event_name,
                    "start": start_ts,
                    "end": end_ts,
                    "mean_beta_inside": mean_in,
                    "mean_beta_outside": mean_out,
                    "delta_beta": delta,
                    "pct_change": pct,
                    "n_inside": int(inside.count()),
                    "n_outside": int(outside.count()),
                }
            )

    if not records:
        return pd.DataFrame()

    result = pd.DataFrame(records)
    return result


# ---------------------------------------------------------------------------
# 5. forecast_beta
# ---------------------------------------------------------------------------

def forecast_beta(
    series: pd.Series,
    horizon: int = 14,
    order: Tuple[int, int, int] = (2, 1, 2),
) -> dict:
    """Fit an ARIMA model and a naive baseline on β(t), evaluate on held-out tail.

    The last *horizon* observations form the test set; the remaining data are
    used for training.  A naive baseline (last observed value repeated) is fit
    on the same split.  Both models are evaluated with RMSE and MAE.

    Parameters
    ----------
    series : pd.Series
        β time series (e.g. beta_df['beta']).  NaNs are dropped.
    horizon : int
        Number of steps to forecast (also used as hold-out size).
    order : tuple of (p, d, q)
        ARIMA order passed to ``statsmodels.tsa.arima.model.ARIMA``.

    Returns
    -------
    dict with keys:
        arima_forecast   – pd.Series, ARIMA point forecasts over the horizon
        naive_forecast   – pd.Series, naive last-value forecasts over the horizon
        arima_insample   – pd.Series, in-sample fitted values (training portion)
        test_actual      – pd.Series, actual test values
        arima_rmse       – float
        arima_mae        – float
        naive_rmse       – float
        naive_mae        – float
        order            – tuple, ARIMA order used
        horizon          – int
        success          – bool, False if ARIMA failed (naive only returned)
        message          – str, any warning / error message
    """
    if not _HAS_STATSMODELS:
        raise ImportError("statsmodels is required for forecast_beta()")

    import warnings

    clean = series.dropna()
    n = len(clean)

    # Minimum viable series: need at least horizon + order[0] + order[2] + 5
    min_len = horizon + sum(order) + 5
    if n < min_len:
        msg = f"Series too short ({n} obs) for horizon={horizon}, order={order}."
        logger.warning(msg)
        return {
            "arima_forecast": pd.Series(dtype=float),
            "naive_forecast": pd.Series(dtype=float),
            "arima_insample": pd.Series(dtype=float),
            "test_actual": pd.Series(dtype=float),
            "arima_rmse": np.nan,
            "arima_mae": np.nan,
            "naive_rmse": np.nan,
            "naive_mae": np.nan,
            "order": order,
            "horizon": horizon,
            "success": False,
            "message": msg,
        }

    train = clean.iloc[:-horizon]
    test = clean.iloc[-horizon:]

    # Naive baseline: last training value repeated.
    naive_pred = pd.Series(
        np.full(horizon, train.iloc[-1]),
        index=test.index,
    )
    naive_rmse = float(np.sqrt(np.mean((test.values - naive_pred.values) ** 2)))
    naive_mae = float(np.mean(np.abs(test.values - naive_pred.values)))

    # ARIMA fit — suppress convergence/optimization warnings here.
    arima_forecast = pd.Series(dtype=float)
    arima_insample = pd.Series(dtype=float)
    arima_rmse = np.nan
    arima_mae = np.nan
    success = False
    message = ""

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = _ARIMA(train, order=order)
            fit = model.fit()

        arima_insample = pd.Series(fit.fittedvalues, index=train.index)
        fc_result = fit.get_forecast(steps=horizon)
        arima_forecast = pd.Series(fc_result.predicted_mean.values, index=test.index)
        arima_rmse = float(np.sqrt(np.mean((test.values - arima_forecast.values) ** 2)))
        arima_mae = float(np.mean(np.abs(test.values - arima_forecast.values)))
        success = True

    except Exception as exc:
        message = f"ARIMA({order}) failed: {exc}"
        logger.warning(message)
        # Return naive-only results.
        arima_forecast = naive_pred.copy()

    return {
        "arima_forecast": arima_forecast,
        "naive_forecast": naive_pred,
        "arima_insample": arima_insample,
        "test_actual": test,
        "arima_rmse": arima_rmse,
        "arima_mae": arima_mae,
        "naive_rmse": naive_rmse,
        "naive_mae": naive_mae,
        "order": order,
        "horizon": horizon,
        "success": success,
        "message": message,
    }


# ---------------------------------------------------------------------------
# 6. seasonal_decompose_beta
# ---------------------------------------------------------------------------

def seasonal_decompose_beta(
    series: pd.Series,
    period: int = 7,
):
    """Decompose β(t) into trend, seasonal, and residual components.

    Uses ``statsmodels.tsa.seasonal.seasonal_decompose`` (additive model).
    Short series that cannot support the decomposition (fewer than 2 × period
    observations) are handled gracefully by returning None.

    Parameters
    ----------
    series : pd.Series
        β time series indexed by date.  NaNs are interpolated linearly before
        decomposition; if the series is still too short, None is returned.
    period : int
        Seasonal period in time-steps (default 7 = weekly rhythm).

    Returns
    -------
    statsmodels DecomposeResult, or None if the series is too short.
    """
    if not _HAS_STATSMODELS:
        raise ImportError("statsmodels is required for seasonal_decompose_beta()")

    clean = series.dropna()
    # Linear interpolation to fill any interior gaps.
    clean = clean.interpolate(method="linear")

    min_obs = 2 * period
    if len(clean) < min_obs:
        logger.warning(
            "seasonal_decompose_beta: series too short (%d obs) for period=%d "
            "(need >= %d).  Returning None.",
            len(clean), period, min_obs,
        )
        return None

    return _sm_seasonal_decompose(clean, model="additive", period=period, extrapolate_trend="freq")


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")  # suppress noisy fitting/convergence output

    import sys
    import os
    # Ensure src/ is on the path when run directly.
    sys.path.insert(0, os.path.dirname(__file__))

    from data_schema import make_synthetic_individual, SyntheticConfig

    print("=" * 60)
    print("dynamics.py — smoke test")
    print("=" * 60)

    # ── 1. Generate synthetic individual ──────────────────────────────────
    print("\n[1] Generating synthetic individual (n_clients=600, 2019)…")
    cfg = SyntheticConfig(n_clients=600, start="2019-01-01", end="2019-12-31", seed=1)
    individual = make_synthetic_individual(cfg)
    all_dates = individual.index.get_level_values("date").unique().sort_values()
    print(f"    Dates available: {len(all_dates)}")
    print(f"    Total rows:      {len(individual):,}")

    # ── 2. Sample ~40 dates evenly spread across the year ─────────────────
    print("\n[2] Sampling 40 dates for beta series computation…")
    step = max(1, len(all_dates) // 40)
    sampled_dates = [d.strftime("%Y-%m-%d") for d in all_dates[::step]][:40]
    print(f"    Using {len(sampled_dates)} dates  "
          f"({sampled_dates[0]} … {sampled_dates[-1]})")

    # ── 3. Compute beta series ─────────────────────────────────────────────
    print("\n[3] Computing beta series (method='mls')…")
    beta_df = compute_beta_series(individual, dates=sampled_dates, method="mls")
    print(f"    Rows returned:  {len(beta_df)}")
    if not beta_df.empty:
        print(f"    beta  — mean={beta_df['beta'].mean():.4f}, "
              f"std={beta_df['beta'].std():.4f}, "
              f"min={beta_df['beta'].min():.4f}, "
              f"max={beta_df['beta'].max():.4f}")
        print(f"    total_activity — mean={beta_df['total_activity'].mean():.1f}")

    # ── 4. Stationarity (ADF) test ────────────────────────────────────────
    print("\n[4] ADF stationarity test on β series…")
    adf = stationarity_test(beta_df["beta"])
    print(f"    ADF statistic : {adf['adf_statistic']:.4f}")
    print(f"    p-value       : {adf['p_value']:.4f}")
    print(f"    is_stationary : {adf['is_stationary']}  "
          f"(critical 5%: {adf['critical_values'].get('5%', 'n/a')})")

    # ── 5. Correlation β ↔ total_activity ─────────────────────────────────
    print("\n[5] Correlation β ↔ total_activity…")
    corr = correlate_beta_activity(beta_df)
    print(f"    Pearson  r={corr['pearson_r']:.4f}  p={corr['pearson_p']:.4f}")
    print(f"    Spearman r={corr['spearman_r']:.4f}  p={corr['spearman_p']:.4f}")
    print(f"    n={corr['n']}   {corr['note']}")

    # ── 6. Event detection ────────────────────────────────────────────────
    print("\n[6] Event detection (2019 windows only)…")
    events_2019: Dict[str, List[Tuple[str, str]]] = {
        "new_year_peak": [("2019-12-15", "2019-12-31")],
        "summer_dip":    [("2019-07-01", "2019-08-31")],
    }
    ev_df = detect_events(beta_df, events=events_2019)
    if ev_df.empty:
        print("    No event windows overlap with available dates.")
    else:
        print(ev_df[["event", "start", "end",
                     "mean_beta_inside", "mean_beta_outside",
                     "delta_beta", "pct_change",
                     "n_inside"]].to_string(index=False))

    # ── 7. Seasonal decomposition ─────────────────────────────────────────
    print("\n[7] Seasonal decomposition (period=7)…")
    decomp = seasonal_decompose_beta(beta_df["beta"], period=7)
    if decomp is None:
        print("    Series too short for decomposition — skipped.")
    else:
        trend_vals = decomp.trend.dropna()
        print(f"    Trend range: {trend_vals.min():.4f} – {trend_vals.max():.4f}")
        seasonal_amp = decomp.seasonal.max() - decomp.seasonal.min()
        print(f"    Seasonal amplitude: {seasonal_amp:.4f}")

    # ── 8. ARIMA forecast ─────────────────────────────────────────────────
    print("\n[8] ARIMA(2,1,2) forecast (horizon=8)…")
    fc = forecast_beta(beta_df["beta"], horizon=8, order=(2, 1, 2))
    print(f"    ARIMA success: {fc['success']}")
    if fc["message"]:
        print(f"    Message: {fc['message']}")
    print(f"    ARIMA  RMSE={fc['arima_rmse']:.4f}  MAE={fc['arima_mae']:.4f}")
    print(f"    Naive  RMSE={fc['naive_rmse']:.4f}  MAE={fc['naive_mae']:.4f}")
    if not fc["arima_forecast"].empty:
        print(f"    Forecast values: {fc['arima_forecast'].values.round(4).tolist()}")

    print("\n" + "=" * 60)
    print("Smoke test PASSED — no exceptions raised.")
    print("=" * 60)
