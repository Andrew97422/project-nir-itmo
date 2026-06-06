"""
data_schema.py — Unified data loading, preprocessing, and synthetic generation
for the modified Maxwell-Boltzmann consumer-activity study.

This module gives every notebook a single, reproducible entry point that turns
raw transaction CSVs into the ``individual`` structure consumed by
``model.calc_distr_params`` and the figure notebooks:

    individual : pd.DataFrame
        MultiIndex = (date: datetime64, client: int)
        Columns    = ['s', 'so', 'sr']  (log10 spend per value axis, per day)

Real raw-export schema (bank transaction CSVs)
----------------------------------------------
The project owner's files (transactN_MK.csv for D2; transact_18_22.csv for D1)
use the bank's original column names. The relevant ones are:

    CustomerKey : int    anonymized client id          -> client
    CARD        : int    payment-card id               -> card
    DATE        : str    transaction date (YYYY-MM-DD) -> date
    AMOUNT_EQ   : float  RUB-equivalent amount          -> amt
    MCC         : int    Merchant Category Code         -> mcc

The raw files do NOT carry group/value columns; those are derived from MCC via
``mcc_mapping.csv`` (columns: mcc, group, value). Use :func:`load_individual_real`
as the single entry point for these files.

Value-category mapping
----------------------
survival       : food, outfit, health, dwelling
socialization  : travel, nonfood, telecom, misc, remote
self_realization : fun, kids, beauty, charity

The synthetic generator (``make_synthetic_*``) is retained only for offline
unit testing of this module; production notebooks load the real CSVs.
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

# ─────────────────────────────────────────────────────────────────────────────
# Real-file column aliases
# ─────────────────────────────────────────────────────────────────────────────
# The raw transaction exports (transactN_MK.csv, transact_18_22.csv) use the
# bank's original column names. We map them onto the canonical schema
# (client/card/date/amt/mcc) so the rest of the pipeline is source-agnostic.
# Keys are lower-cased; matching is case-insensitive.
COLUMN_ALIASES: Dict[str, str] = {
    # client id
    "customerkey": "client",
    "customer_id": "client",
    "client": "client",
    "client_id": "client",
    # card id
    "card": "card",
    "card_id": "card",
    # date
    "date": "date",
    "trans_date": "date",
    # amount — AMOUNT_EQ is the RUB-equivalent amount, the right field to use
    "amount_eq": "amt",
    "amt": "amt",
    "amount": "amt",
    "pay_amt": "pay_amt",   # original currency amount (kept, not used by default)
    # merchant category code
    "mcc": "mcc",
}

# Columns we actually need downstream; everything else is dropped on load to
# keep memory low on the multi-GB files.
CANONICAL_KEEP: Tuple[str, ...] = ("client", "card", "date", "amt", "mcc")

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

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename real-file columns to the canonical schema via COLUMN_ALIASES.

    Matching is case-insensitive. Columns with no alias are left untouched so
    that, e.g., an already-canonical ``group``/``value`` column survives.
    """
    rename: Dict[str, str] = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in COLUMN_ALIASES:
            rename[col] = COLUMN_ALIASES[key]
    return df.rename(columns=rename)


def load_mcc_mapping(path: str) -> pd.DataFrame:
    """Load mcc_mapping.csv (columns: mcc, group, value) as a lookup frame.

    Returns a DataFrame indexed by integer ``mcc`` with ``group`` and ``value``
    columns, both lower-cased and stripped.
    """
    m = pd.read_csv(path)
    m.columns = [c.strip().lower() for c in m.columns]
    if not {"mcc", "group", "value"}.issubset(m.columns):
        raise KeyError(
            f"mcc_mapping must have columns mcc/group/value, got {list(m.columns)}"
        )
    m["mcc"] = pd.to_numeric(m["mcc"], errors="coerce").astype("Int64")
    m["group"] = m["group"].astype(str).str.strip().str.lower()
    m["value"] = m["value"].astype(str).str.strip().str.lower()
    return m.dropna(subset=["mcc"]).set_index("mcc")[["group", "value"]]


def attach_value_from_mcc(
    df: pd.DataFrame,
    mcc_map: pd.DataFrame,
    mcc_col: str = "mcc",
) -> pd.DataFrame:
    """Derive ``group`` and ``value`` columns from MCC using the mapping table.

    Rows whose MCC is absent from the mapping get value 'unmapped' and are
    dropped by build_individual's value filter.
    """
    out = df.copy()
    out[mcc_col] = pd.to_numeric(out[mcc_col], errors="coerce").astype("Int64")
    out["group"] = out[mcc_col].map(mcc_map["group"])
    out["value"] = out[mcc_col].map(mcc_map["value"])
    # Fall back to the built-in group→value map if the table lacked a value.
    missing_val = out["value"].isna() & out["group"].notna()
    out.loc[missing_val, "value"] = out.loc[missing_val, "group"].map(GROUP_TO_VALUE)
    out["value"] = out["value"].fillna("unmapped")
    return out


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
    require_all_axes: bool = True,
) -> pd.DataFrame:
    """
    Transform raw transactions into the per-client/per-day state vector frame.

    Pipeline
    --------
    1. (optional) inflation adjustment  → ``amt_real``
    2. attach/validate value category
    3. aggregate spend per (date, client, value) — sum or max
    4. log10 transform                  → coordinate on each value axis
    5. pivot to wide form with columns (s, so, sr)
    6. (require_all_axes=True) keep only (date, client) rows active in ALL three
       value categories — the *diversified consumer* population on which the
       activity norm x = ||(s, so, sr)|| is defined consistently across the
       paper (Sections 5.3 and 5.4 share this definition). Rows missing any
       axis are dropped rather than zero-filled, so x never collapses toward 0
       for single-category spenders.

    Parameters
    ----------
    require_all_axes : bool, default True
        If True, only clients with non-missing (s, so, sr) on a given day are
        retained (analogue of ``activity_for_date``'s dropna). If False, missing
        axes are zero-filled (legacy behaviour, full population incl. partial
        spenders).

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

    # Pivot WITHOUT zero-filling so we can distinguish "inactive in this axis"
    # (missing) from a genuine zero coordinate.
    wide = grouped.pivot_table(
        index=[date_col, client_col],
        columns=value_col,
        values="coord",
    )
    # Ensure all three value axes exist as columns (NaN where wholly absent).
    for axis in VALUE_AXES:
        if axis not in wide.columns:
            wide[axis] = np.nan
    wide = wide[list(VALUE_AXES)]
    wide.columns = list(AXIS_COLS)
    wide.index = wide.index.set_names(["date", "client"])
    if require_all_axes:
        # Diversified-consumer definition: keep only rows active in all 3 axes.
        wide = wide.dropna(how="any")
    else:
        wide = wide.fillna(0.0)
    return wide.sort_index()


def _daily_spend_agg(
    df: pd.DataFrame,
    *,
    client_col: str = "client",
    date_col: str = "date",
    spend_col: str = "amt",
    value_col: str = "value",
) -> pd.DataFrame:
    """Sum spend per (date, client, value) for one transaction frame.

    This is the *additive* intermediate the streaming builder accumulates across
    files. Sum-of-spend is additive across files; the log10 transform is applied
    only once at the very end (see :func:`build_individual_streaming`).
    """
    work = attach_value_category(df, value_col=value_col)
    work = work[work[value_col].isin(VALUE_AXES)]
    if work.empty:
        return work.iloc[0:0][[date_col, client_col, value_col, spend_col]]
    work = work.copy()
    work[date_col] = pd.to_datetime(work[date_col])
    return (
        work.groupby([date_col, client_col, value_col], observed=True)[spend_col]
        .sum()
        .reset_index()
    )


def build_individual_streaming(
    files: Iterable[str],
    mcc_map: pd.DataFrame,
    dataset_id: Optional[str] = None,
    *,
    clients: Optional[Iterable[int]] = None,
    chunksize: Optional[int] = 1_000_000,
    deflate: bool = False,
    progress: bool = True,
    require_all_axes: bool = True,
) -> pd.DataFrame:
    """Memory-safe ``individual`` builder for the full multi-file dataset.

    Instead of concatenating every raw transaction file (tens of GB) it processes
    one file at a time, reduces each to the additive per-(date, client, value)
    spend aggregate, and keeps only the running sum. Only after all files are
    consumed does it apply the log10 transform and pivot to (s, so, sr). RAM stays
    proportional to the number of *distinct* (date, client, value) keys, not to
    the raw row count.

    Note: inflation deflation (``deflate=True``) is applied per file before
    aggregation; the default for the bank exports is ``deflate=False``.
    """
    files = list(files)
    acc: Optional[pd.DataFrame] = None
    for k, fp in enumerate(files, 1):
        if progress:
            print(f"  [{k}/{len(files)}] {os.path.basename(fp)} …", flush=True)
        tx = load_real_transactions(fp, mcc_map, clients=clients, chunksize=chunksize)
        if tx.empty:
            continue
        if deflate and dataset_id is not None and dataset_id in inflation_datasets:
            tx = adjust_for_inflation(tx, dataset_id, amt_col="amt", date_col="date")
            spend = "amt_real"
        else:
            spend = "amt"
        part = _daily_spend_agg(tx, spend_col=spend)
        part = part.rename(columns={spend: "amt"})
        if part.empty:
            continue
        if acc is None:
            acc = part
        else:
            acc = (
                pd.concat([acc, part], ignore_index=True)
                .groupby(["date", "client", "value"], observed=True)["amt"]
                .sum()
                .reset_index()
            )
    if acc is None or acc.empty:
        raise ValueError("No usable transactions found across the provided files.")

    # Final log10 transform + pivot to (s, so, sr).
    # No zero-fill at pivot time: a missing axis means the client was inactive in
    # that value category that day, which is distinct from a zero coordinate.
    acc["amt"] = acc["amt"].clip(lower=1e-6)
    acc["coord"] = np.log10(acc["amt"])
    wide = acc.pivot_table(
        index=["date", "client"], columns="value", values="coord"
    )
    for axis in VALUE_AXES:
        if axis not in wide.columns:
            wide[axis] = np.nan
    wide = wide[list(VALUE_AXES)]
    wide.columns = list(AXIS_COLS)
    wide.index = wide.index.set_names(["date", "client"])
    if require_all_axes:
        # Diversified-consumer definition (consistent with build_individual and
        # activity_for_date): keep only rows active in all three value axes.
        wide = wide.dropna(how="any")
    else:
        wide = wide.fillna(0.0)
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
    """Convenience: raw CSV path → ``individual`` frame in one call.

    Assumes the CSV already uses the canonical schema (client/card/date/amt/
    group or value). For the bank's raw exports use :func:`load_real_transactions`
    instead, which handles column aliases and MCC→value mapping.
    """
    raw = load_raw_csv(path, nrows=nrows)
    return build_individual(raw, dataset_id=dataset_id, deflate=deflate, **build_kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# Real bank-export loaders (transactN_MK.csv, transact_18_22.csv)
# ─────────────────────────────────────────────────────────────────────────────

def load_real_transactions(
    path: str,
    mcc_map: pd.DataFrame,
    *,
    clients: Optional[Iterable[int]] = None,
    nrows: Optional[int] = None,
    chunksize: Optional[int] = 1_000_000,
    usecols_extra: Iterable[str] = (),
) -> pd.DataFrame:
    """Load a raw bank-export CSV into the canonical transaction schema.

    Handles the real files (e.g. transact0_1K.csv, transact_18_22.csv):
      * renames CustomerKey/AMOUNT_EQ/DATE/MCC/CARD → client/amt/date/mcc/card,
      * keeps only the columns the model needs (low memory on multi-GB files),
      * attaches group/value from the MCC mapping table,
      * reads in chunks so 1–6 GB files stream without exhausting RAM.

    Parameters
    ----------
    path : str
        Path to the raw transaction CSV.
    mcc_map : pd.DataFrame
        Output of :func:`load_mcc_mapping`.
    clients : iterable of int, optional
        If given, keep only these client ids (handy for sampling a subset out
        of a huge file without loading everything first).
    nrows : int, optional
        Cap on total rows read (debug / quick tests).
    chunksize : int, optional
        Rows per chunk. Set to None to read in one shot (small files only).
    usecols_extra : iterable of str
        Extra raw column names to retain (rarely needed).

    Returns
    -------
    pd.DataFrame with columns client, card, date, amt, mcc, group, value.
    """
    client_set = set(int(c) for c in clients) if clients is not None else None

    # Discover the header so we only request columns that actually exist and
    # can build a precise usecols list (massively reduces I/O on wide files).
    header = pd.read_csv(path, nrows=0)
    canon_by_raw: Dict[str, str] = {}
    for col in header.columns:
        key = str(col).strip().lower()
        if key in COLUMN_ALIASES:
            canon_by_raw[col] = COLUMN_ALIASES[key]
    # Which raw columns map onto something we keep?
    wanted_canon = set(CANONICAL_KEEP) | set(usecols_extra)
    raw_usecols = [raw for raw, canon in canon_by_raw.items() if canon in wanted_canon]
    if not any(canon_by_raw.get(c) == "client" for c in raw_usecols):
        raise KeyError(
            f"No client-id column found in {path}. "
            f"Columns seen: {list(header.columns)[:12]}..."
        )

    def _process(chunk: pd.DataFrame) -> pd.DataFrame:
        chunk = normalize_columns(chunk)
        # Coerce types and drop unusable rows early.
        chunk["client"] = pd.to_numeric(chunk["client"], errors="coerce")
        chunk["amt"] = pd.to_numeric(chunk["amt"], errors="coerce")
        chunk = chunk.dropna(subset=["client", "amt", "date"])
        chunk["client"] = chunk["client"].astype("int64")
        if client_set is not None:
            chunk = chunk[chunk["client"].isin(client_set)]
        if chunk.empty:
            return chunk
        chunk = attach_value_from_mcc(chunk, mcc_map)
        keep = [c for c in ("client", "card", "date", "amt", "mcc", "group", "value")
                if c in chunk.columns]
        return chunk[keep]

    read_kw = dict(usecols=raw_usecols, nrows=nrows)
    if chunksize:
        parts: List[pd.DataFrame] = []
        seen = 0
        for chunk in pd.read_csv(path, chunksize=chunksize, **read_kw):
            parts.append(_process(chunk))
            seen += len(chunk)
            if nrows is not None and seen >= nrows:
                break
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    else:
        df = _process(pd.read_csv(path, **read_kw))
    return df


def load_individual_real(
    path: str,
    mcc_map_path: str,
    dataset_id: Optional[str] = None,
    *,
    clients: Optional[Iterable[int]] = None,
    nrows: Optional[int] = None,
    chunksize: Optional[int] = 1_000_000,
    deflate: bool = False,
) -> pd.DataFrame:
    """One-call helper: raw bank CSV + mcc_mapping.csv → ``individual`` frame.

    Example
    -------
    >>> mcc = load_mcc_mapping("data/mcc_mapping.csv")
    >>> ind = load_individual_real("data/transact0_1K.csv",
    ...                            "data/mcc_mapping.csv",
    ...                            dataset_id=DATASET_2)
    """
    mcc_map = load_mcc_mapping(mcc_map_path)
    tx = load_real_transactions(
        path, mcc_map, clients=clients, nrows=nrows, chunksize=chunksize
    )
    if tx.empty:
        raise ValueError(f"No usable transactions loaded from {path}.")
    return build_individual(tx, dataset_id=dataset_id, deflate=deflate)


def sample_client_ids(
    path: str,
    n_clients: int,
    *,
    client_col_aliases: Tuple[str, ...] = ("CustomerKey", "customer_id", "client"),
    scan_rows: int = 2_000_000,
    seed: int = 42,
) -> List[int]:
    """Return up to ``n_clients`` distinct client ids found in the first
    ``scan_rows`` rows of a file — a cheap way to pick a sample subset from a
    huge export without reading it whole.
    """
    header = pd.read_csv(path, nrows=0)
    col = next(
        (c for c in header.columns
         if str(c).strip().lower() in {a.lower() for a in client_col_aliases}),
        None,
    )
    if col is None:
        raise KeyError(f"No client column among {client_col_aliases} in {path}")
    ids = pd.read_csv(path, usecols=[col], nrows=scan_rows)[col]
    ids = pd.to_numeric(ids, errors="coerce").dropna().astype("int64").unique()
    rng = np.random.default_rng(seed)
    if len(ids) > n_clients:
        ids = rng.choice(ids, size=n_clients, replace=False)
    return sorted(int(i) for i in ids)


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
