"""
data_schema.py — Unified data loading, preprocessing, and synthetic generation
for the modified Maxwell-Boltzmann consumer-activity study.

This module gives every notebook a single, reproducible entry point that turns
raw transaction CSVs into the ``individual`` structure consumed by
``model.calc_distr_params`` and the figure notebooks:

    individual : pd.DataFrame
        MultiIndex = (date: datetime64, client: int)
        Columns    = ['s', 'so', 'sr']  (log10 spend per value axis, per day)

Column schema of the raw CSV (provided by the project owner)
------------------------------------------------------------
client : int    anonymized client id
card   : int    payment-card id
date   : str    transaction date  (parsed to datetime)
amt    : float  transaction amount (monetary units)
mcc    : int    Merchant Category Code
group  : str    food/travel/fun/outfit/health/dwelling/nonfood/
                telecom/misc/remote/kids/beauty/charity
value  : str    survival / socialization / self_realization

Value-category mapping
----------------------
survival       : food, outfit, health, dwelling
socialization  : travel, nonfood, telecom, misc, remote
self_realization : fun, kids, beauty, charity

The module is import-safe (no side effects) and works whether or not the real
CSVs are present: if they are missing you can still develop and test every
notebook end-to-end on ``make_synthetic_transactions``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

try:  # inflation tables live in the existing data.py module
    from data import inflation_datasets
except Exception:  # pragma: no cover - allows standalone import
    inflation_datasets = {}


# ─────────────────────────────────────────────────────────────────────────────
# Constants — the canonical group → value mapping
# ─────────────────────────────────────────────────────────────────────────────

GROUP_TO_VALUE: Dict[str, str] = {
    # survival
    "food": "survival",
    "outfit": "survival",
    "health": "survival",
    "dwelling": "survival",
    # socialization
    "travel": "socialization",
    "nonfood": "socialization",
    "telecom": "socialization",
    "misc": "socialization",
    "remote": "socialization",
    # self_realization
    "fun": "self_realization",
    "kids": "self_realization",
    "beauty": "self_realization",
    "charity": "self_realization",
}

VALUE_AXES: Tuple[str, str, str] = ("survival", "socialization", "self_realization")

# Short column names used inside ``individual`` (match model.py's (s, so, sr)).
VALUE_TO_AXIS: Dict[str, str] = {
    "survival": "s",
    "socialization": "so",
    "self_realization": "sr",
}
AXIS_COLS: Tuple[str, str, str] = ("s", "so", "sr")

# Known dataset ids the inflation tables are keyed on.
DATASET_1 = "dataset_1"
DATASET_2 = "dataset_2"


# ─────────────────────────────────────────────────────────────────────────────
# Inflation adjustment
# ─────────────────────────────────────────────────────────────────────────────

def _monthly_inflation_factor(dataset_id: str) -> pd.Series:
    """
    Build a multiplicative deflator indexed by month-period.

    The inflation tables store year-over-year inflation in percent for each
    month. We convert this into a cumulative deflator that re-expresses every
    nominal amount in the price level of the *earliest* available month, so
    that spending changes reflect real activity rather than price growth.

    Returns
    -------
    pd.Series  index = pd.Period('M'), value = factor to multiply nominal amt by.
    """
    if dataset_id not in inflation_datasets:
        raise ValueError(
            f"No inflation table for '{dataset_id}'. "
            f"Available: {list(inflation_datasets)}"
        )
    tbl = pd.DataFrame(inflation_datasets[dataset_id])
    infl_col = [c for c in tbl.columns if c != "Date"][0]
    tbl["period"] = pd.to_datetime(tbl["Date"], format="%m.%Y").dt.to_period("M")
    tbl = tbl.sort_values("period").reset_index(drop=True)

    # Monthly factor implied by y/y inflation: (1 + yoy/100) ** (1/12).
    monthly_rate = (1.0 + tbl[infl_col].to_numpy() / 100.0) ** (1.0 / 12.0)
    # Cumulative price index from the first month forward.
    price_index = np.cumprod(monthly_rate)
    # Deflate to the first month's price level.
    deflator = price_index[0] / price_index
    return pd.Series(deflator, index=tbl["period"], name="deflator")


def adjust_for_inflation(
    df: pd.DataFrame,
    dataset_id: str,
    amt_col: str = "amt",
    date_col: str = "date",
) -> pd.DataFrame:
    """Return a copy of ``df`` with an inflation-adjusted ``amt_real`` column."""
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    deflator = _monthly_inflation_factor(dataset_id)
    periods = out[date_col].dt.to_period("M")
    factors = periods.map(deflator).astype(float)
    # Months outside the table (e.g. pre-table zero-inflation period) keep nominal.
    factors = factors.fillna(1.0)
    out["amt_real"] = out[amt_col].to_numpy() * factors.to_numpy()
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Raw CSV → individual state vectors
# ─────────────────────────────────────────────────────────────────────────────

def attach_value_category(
    df: pd.DataFrame,
    group_col: str = "group",
    value_col: str = "value",
) -> pd.DataFrame:
    """
    Ensure a clean ``value`` column exists.

    If ``value`` is already present it is validated; otherwise it is derived
    from ``group`` via :data:`GROUP_TO_VALUE`. Rows whose group is unknown are
    labelled 'unmapped' and dropped downstream.
    """
    out = df.copy()
    if value_col in out.columns and out[value_col].notna().any():
        out[value_col] = out[value_col].astype(str).str.strip().str.lower()
    elif group_col in out.columns:
        out[value_col] = (
            out[group_col].astype(str).str.strip().str.lower().map(GROUP_TO_VALUE)
        )
    else:
        raise KeyError(
            f"Neither '{value_col}' nor '{group_col}' present to derive value axis."
        )
    out[value_col] = out[value_col].fillna("unmapped")
    return out


def build_individual(
    df: pd.DataFrame,
    dataset_id: Optional[str] = None,
    *,
    client_col: str = "client",
    date_col: str = "date",
    amt_col: str = "amt",
    value_col: str = "value",
    group_col: str = "group",
    deflate: bool = True,
    daily_aggregation: str = "sum",
) -> pd.DataFrame:
    """
    Transform raw transactions into the per-client/per-day state vector frame.

    Pipeline
    --------
    1. (optional) inflation adjustment  → ``amt_real``
    2. attach/validate value category
    3. aggregate spend per (date, client, value) — sum or max
    4. log10 transform                  → coordinate on each value axis
    5. pivot to wide form with columns (s, so, sr); missing axes → 0

    Returns
    -------
    pd.DataFrame with MultiIndex (date, client) and columns ('s', 'so', 'sr').
    """
    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col])

    if deflate and dataset_id is not None and dataset_id in inflation_datasets:
        work = adjust_for_inflation(work, dataset_id, amt_col=amt_col, date_col=date_col)
        spend_col = "amt_real"
    else:
        spend_col = amt_col

    work = attach_value_category(work, group_col=group_col, value_col=value_col)
    work = work[work[value_col].isin(VALUE_AXES)]

    # Daily spend per value category, per client.
    grouped = (
        work.groupby([date_col, client_col, value_col])[spend_col]
        .agg(daily_aggregation)
        .reset_index()
    )
    # Guard against non-positive amounts before log.
    grouped[spend_col] = grouped[spend_col].clip(lower=1e-6)
    grouped["coord"] = np.log10(grouped[spend_col])

    wide = grouped.pivot_table(
        index=[date_col, client_col],
        columns=value_col,
        values="coord",
        fill_value=0.0,
    )
    # Normalise column order/names to (s, so, sr).
    for axis in VALUE_AXES:
        if axis not in wide.columns:
            wide[axis] = 0.0
    wide = wide[list(VALUE_AXES)]
    wide.columns = list(AXIS_COLS)
    wide.index = wide.index.set_names(["date", "client"])
    return wide.sort_index()


def activity_series(individual: pd.DataFrame) -> pd.Series:
    """Euclidean norm ||s, so, sr|| per (date, client) — the activity x."""
    return pd.Series(
        np.linalg.norm(individual[list(AXIS_COLS)].to_numpy(), axis=1),
        index=individual.index,
        name="x",
    )


def activity_for_date(
    individual: pd.DataFrame,
    date: str,
    min_clients: int = 50,
) -> Optional[np.ndarray]:
    """Return the vector of activity values x for a single date (or None)."""
    try:
        day = individual.loc[date]
    except KeyError:
        return None
    if len(day) < min_clients:
        return None
    return np.linalg.norm(day[list(AXIS_COLS)].to_numpy(), axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# CSV loaders (real data)
# ─────────────────────────────────────────────────────────────────────────────

def load_raw_csv(
    path: str,
    parse_dates: Iterable[str] = ("date",),
    dtype: Optional[dict] = None,
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    """Thin, typed wrapper around ``pd.read_csv`` for the transaction schema."""
    default_dtype = {"client": "int64", "mcc": "int64", "amt": "float64"}
    if dtype:
        default_dtype.update(dtype)
    # Only pass dtypes for columns that exist to avoid read errors.
    usable = {k: v for k, v in default_dtype.items()}
    return pd.read_csv(
        path,
        parse_dates=list(parse_dates),
        dtype={k: v for k, v in usable.items() if k != "date"},
        nrows=nrows,
    )


def load_individual_from_csv(
    path: str,
    dataset_id: str,
    *,
    deflate: bool = True,
    nrows: Optional[int] = None,
    **build_kwargs,
) -> pd.DataFrame:
    """Convenience: raw CSV path → ``individual`` frame in one call."""
    raw = load_raw_csv(path, nrows=nrows)
    return build_individual(raw, dataset_id=dataset_id, deflate=deflate, **build_kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic data generator (for offline development / CI)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SyntheticConfig:
    """Parameters controlling the synthetic transaction generator."""

    n_clients: int = 2000
    start: str = "2018-01-01"
    end: str = "2019-12-31"
    seed: int = 42
    # Average transactions per client per active day.
    daily_txn_lambda: float = 1.4
    # Probability a given client is active on a given day.
    active_prob: float = 0.35
    # Log-normal spend parameters per value axis (mu, sigma) in log-money.
    spend_params: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {
            "survival": (6.2, 1.1),
            "socialization": (5.4, 1.3),
            "self_realization": (5.0, 1.4),
        }
    )
    # Seasonal/holiday boost knobs (multiplicative on spend).
    newyear_boost: float = 1.6
    summer_dip: float = 0.8
    covid_dip: float = 0.6  # only relevant if the date range covers 2020.


# group → value lists, reused to assign realistic groups
_VALUE_GROUPS: Dict[str, List[str]] = {
    "survival": ["food", "outfit", "health", "dwelling"],
    "socialization": ["travel", "nonfood", "telecom", "misc", "remote"],
    "self_realization": ["fun", "kids", "beauty", "charity"],
}

# A tiny MCC pool per group (values are illustrative, not authoritative).
_GROUP_MCC: Dict[str, List[int]] = {
    "food": [5411, 5412, 5462],
    "outfit": [5651, 5691, 5621],
    "health": [8011, 5912, 8021],
    "dwelling": [5200, 5211, 4900],
    "travel": [3000, 4111, 4511],
    "nonfood": [5999, 5732, 5311],
    "telecom": [4814, 4812, 4899],
    "misc": [5999, 7299, 7399],
    "remote": [4816, 5817, 5818],
    "fun": [7832, 7922, 5813],
    "kids": [5641, 8351, 5945],
    "beauty": [7230, 7298, 5977],
    "charity": [8398, 8641, 8699],
}


def _seasonal_multiplier(date: pd.Timestamp, cfg: SyntheticConfig) -> float:
    """Multiplicative spend factor encoding holidays, summer, COVID."""
    m, d = date.month, date.day
    factor = 1.0
    if m == 12 and d >= 15:          # pre-New-Year spike
        factor *= cfg.newyear_boost
    if m in (7, 8):                  # summer dip
        factor *= cfg.summer_dip
    if date.year == 2020 and m in (3, 4, 5):  # COVID lockdown dip
        factor *= cfg.covid_dip
    return factor


def make_synthetic_transactions(cfg: Optional[SyntheticConfig] = None) -> pd.DataFrame:
    """
    Generate a realistic synthetic transaction table matching the real schema.

    The output reproduces the qualitative properties the model relies on:
    heavy right-skew, value-axis structure, holiday spikes, and a COVID dip,
    so notebooks can be developed and validated without the proprietary CSVs.

    Returns a DataFrame with columns:
        client, card, date, amt, mcc, group, value
    """
    cfg = cfg or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)
    dates = pd.date_range(cfg.start, cfg.end, freq="D")

    # Per-client baseline "wealth" multiplier (log-normal) → some cold/hot clients.
    client_scale = rng.lognormal(mean=0.0, sigma=0.6, size=cfg.n_clients)

    records: List[dict] = []
    values = list(cfg.spend_params)
    for di, date in enumerate(dates):
        season = _seasonal_multiplier(date, cfg)
        active_mask = rng.random(cfg.n_clients) < cfg.active_prob
        active_clients = np.nonzero(active_mask)[0]
        if active_clients.size == 0:
            continue
        n_txn = rng.poisson(cfg.daily_txn_lambda, size=active_clients.size) + 1
        for ci, k in zip(active_clients, n_txn):
            for _ in range(int(k)):
                value = values[rng.integers(len(values))]
                mu, sigma = cfg.spend_params[value]
                amt = float(
                    np.exp(rng.normal(mu, sigma))
                    * client_scale[ci]
                    * season
                )
                amt = max(amt, 0.01)
                group = _VALUE_GROUPS[value][rng.integers(len(_VALUE_GROUPS[value]))]
                mcc = _GROUP_MCC[group][rng.integers(len(_GROUP_MCC[group]))]
                records.append(
                    {
                        "client": int(ci),
                        "card": int(ci) * 10 + rng.integers(0, 2),
                        "date": date,
                        "amt": round(amt, 2),
                        "mcc": int(mcc),
                        "group": group,
                        "value": value,
                    }
                )
    df = pd.DataFrame.from_records(records)
    return df


def make_synthetic_individual(
    cfg: Optional[SyntheticConfig] = None,
    dataset_id: str = DATASET_2,
    deflate: bool = False,
) -> pd.DataFrame:
    """Generate synthetic transactions and reduce them to the ``individual`` frame."""
    df = make_synthetic_transactions(cfg)
    return build_individual(df, dataset_id=dataset_id, deflate=deflate)


# ─────────────────────────────────────────────────────────────────────────────
# Self-test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating a small synthetic dataset for a smoke test...")
    cfg = SyntheticConfig(n_clients=300, start="2019-01-01", end="2019-03-31")
    tx = make_synthetic_transactions(cfg)
    print(f"  transactions: {len(tx):,}")
    print(tx.head())
    ind = build_individual(tx, dataset_id=DATASET_2, deflate=False)
    print(f"  individual rows: {len(ind):,}; columns: {list(ind.columns)}")
    x = activity_series(ind)
    print(f"  activity x — mean {x.mean():.3f}, max {x.max():.3f}")
    some_date = ind.index.get_level_values("date")[len(ind) // 2].strftime("%Y-%m-%d")
    xv = activity_for_date(ind, some_date, min_clients=1)
    print(f"  activity vector on {some_date}: n={0 if xv is None else len(xv)}")
    print("OK")
