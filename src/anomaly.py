"""
anomaly.py — Anomaly detection and client segmentation based on the modified
Maxwell-Boltzmann consumer-activity model.

This module implements the "Potential applications" section of the paper,
providing two primary capabilities:

1. **Anomaly detection**: clients whose activity x falls in the low-density
   tail of the fitted modified-MB distribution receive a high anomaly score
   (negative log-density).  Flagging is threshold-based (quantile of scores
   across the population on a given reference date).

2. **Client segmentation**: clients are grouped into behavioural segments via
   KMeans or Gaussian Mixture Models on their (s, so, sr, x) feature vector.
   Segments receive human-readable temperature labels ('cold' → lowest mean
   activity, 'hot' → highest) following the inverse-temperature metaphor of
   the Maxwell-Boltzmann model: a low β (low friction / high energy) implies
   high-activity ("hot") clients.

The β ↔ activity relationship is documented in the paper as ρ ≈ −0.57
(Pearson correlation between β and mean x across dates), confirming that
high β → low activity (cold) and low β → high activity (hot).

Imports are side-effect-free; the module is safe to import in notebooks.
"""

from __future__ import annotations

import warnings
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

from model import calc_distr_params, mod_maxwell_boltzmann, consumer_acticity
from data_schema import AXIS_COLS, activity_series


# ─────────────────────────────────────────────────────────────────────────────
# 1. fit_reference_distribution
# ─────────────────────────────────────────────────────────────────────────────

def fit_reference_distribution(
    individual: pd.DataFrame,
    date: str,
    method: str = "mls",
) -> Dict[str, float]:
    """Fit the modified Maxwell-Boltzmann distribution for a single reference date.

    Calls :func:`model.calc_distr_params` internally (which fits both 'mle'
    and 'mls' and evaluates goodness-of-fit metrics) and extracts the row
    matching *method*.

    Parameters
    ----------
    individual : pd.DataFrame
        MultiIndex (date, client) frame with columns ('s', 'so', 'sr').
    date : str
        The reference date to fit (any format accepted by pandas, e.g.
        ``'2019-03-15'``).
    method : {'mls', 'mle'}
        Fitting method.  'mls' uses least-squares curve fitting; 'mle' uses
        maximum-likelihood estimation via L-BFGS-B.

    Returns
    -------
    dict
        ``{'B': float, 'beta': float, 'x0': float, 'alpha': float}`` — the
        four parameters of the modified Maxwell-Boltzmann distribution:

        * **B** — normalisation constant
        * **beta** — inverse-temperature / decay rate  (β > 0)
        * **x0** — location shift; the support is x > x0
        * **alpha** — shape exponent (α ≥ 0)

    Raises
    ------
    ValueError
        If no valid fit could be obtained for the given date/method combination,
        or if ``method`` is not one of the allowed values.
    """
    if method not in {"mls", "mle"}:
        raise ValueError(f"method must be 'mls' or 'mle', got {method!r}")

    results_df = calc_distr_params(individual, date, model_type="modified")

    if results_df.empty:
        raise ValueError(
            f"calc_distr_params returned an empty DataFrame for date={date!r}. "
            "Check that the date is present in `individual` and has enough clients."
        )

    row = results_df[results_df["method"] == method]
    if row.empty:
        raise ValueError(
            f"No {method!r} fit found in calc_distr_params output for date={date!r}. "
            "The fitting may have failed (NaN parameters). "
            "Try method='mle' or choose a date with more clients."
        )

    r = row.iloc[0]
    return {
        "B": float(r["B"]),
        "beta": float(r["beta"]),
        "x0": float(r["x0"]),
        "alpha": float(r["alpha"]),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. anomaly_scores
# ─────────────────────────────────────────────────────────────────────────────

def anomaly_scores(
    x_values: Union[np.ndarray, Sequence[float]],
    params: Dict[str, float],
) -> np.ndarray:
    """Compute per-client anomaly scores as negative log-density.

    Under the modified Maxwell-Boltzmann model the theoretical density at
    activity value *x* is

    .. math::
        f(x) = B\\,(x - x_0)^{\\alpha}\\,\\exp(-\\beta\\,(x - x_0)^2)

    Anomaly score is defined as

    .. math::
        \\text{score}(x) = -\\log f(x)

    Low-density regions (tails) yield large positive scores.  Clients with
    scores above a quantile threshold are considered anomalous.

    Guards applied:

    * Values with x ≤ x0 are outside the model's support; they are assigned
      the maximum finite score in the batch plus a small constant to keep them
      detectable but finite.
    * Zero or near-zero densities (< 1e-300) are replaced with 1e-300 before
      taking the log.

    Parameters
    ----------
    x_values : array-like of float
        Activity values ``x = ||s, so, sr||`` for each client.
    params : dict
        Parameter dict with keys 'B', 'beta', 'x0', 'alpha', as returned by
        :func:`fit_reference_distribution`.

    Returns
    -------
    np.ndarray
        Anomaly scores, one per element of *x_values*.  Higher score = more
        anomalous.
    """
    x = np.asarray(x_values, dtype=float)
    B = params["B"]
    beta = params["beta"]
    x0 = params["x0"]
    alpha = params["alpha"]

    # Compute density for all points; invalid support handled by clipping.
    density = mod_maxwell_boltzmann(x, B, beta, x0, alpha)

    # Flag values in the invalid support region (x <= x0).
    invalid_mask = x <= x0

    # Clip density to avoid log(0).
    density_safe = np.clip(density, 1e-300, None)
    scores = -np.log(density_safe)

    # For invalid-support clients, assign a score clearly above all valid scores.
    if np.any(invalid_mask):
        max_valid = scores[~invalid_mask].max() if np.any(~invalid_mask) else 0.0
        scores[invalid_mask] = max_valid + 1.0

    return scores


# ─────────────────────────────────────────────────────────────────────────────
# 3. detect_anomalies
# ─────────────────────────────────────────────────────────────────────────────

def detect_anomalies(
    individual: pd.DataFrame,
    date: str,
    method: str = "mls",
    quantile: float = 0.99,
) -> pd.DataFrame:
    """Detect anomalous clients on a given date.

    Fits the reference distribution for *date*, computes an anomaly score for
    every client active that day, and flags clients whose score exceeds the
    *quantile* threshold of the score distribution.

    Parameters
    ----------
    individual : pd.DataFrame
        MultiIndex (date, client) frame with columns ('s', 'so', 'sr').
    date : str
        Date to analyse.
    method : {'mls', 'mle'}
        Fitting method passed to :func:`fit_reference_distribution`.
    quantile : float
        Percentile (0 < quantile < 1) above which a client is flagged as
        anomalous.  Default 0.99 flags the top 1 % by anomaly score.

    Returns
    -------
    pd.DataFrame
        Indexed by *client* with columns:

        * **x** — activity value ``||s, so, sr||``
        * **density** — theoretical density under the fitted model
        * **anomaly_score** — negative log-density
        * **is_anomaly** — bool; True if score > *quantile*-th percentile

        Sorted by ``anomaly_score`` descending so top rows are most anomalous.

    Raises
    ------
    KeyError
        If *date* is not present in *individual*.
    ValueError
        If the distribution cannot be fitted (propagated from
        :func:`fit_reference_distribution`).
    """
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must be in (0, 1), got {quantile}")

    # Retrieve the slice for this date.
    try:
        day_df = individual.loc[date]
    except KeyError:
        raise KeyError(f"Date {date!r} not found in individual index.")

    # Fit the reference distribution.
    params = fit_reference_distribution(individual, date, method=method)

    # Compute activity x for each client.
    x_values = np.linalg.norm(day_df[list(AXIS_COLS)].to_numpy(), axis=1)
    client_ids = day_df.index  # the 'client' level after loc[date]

    # Compute densities and scores.
    B, beta, x0, alpha = params["B"], params["beta"], params["x0"], params["alpha"]
    raw_density = mod_maxwell_boltzmann(x_values, B, beta, x0, alpha)
    density_safe = np.clip(raw_density, 1e-300, None)
    scores = anomaly_scores(x_values, params)

    threshold = np.nanquantile(scores, quantile)

    result = pd.DataFrame(
        {
            "x": x_values,
            "density": density_safe,
            "anomaly_score": scores,
            "is_anomaly": scores > threshold,
        },
        index=client_ids,
    )
    result.index.name = "client"
    return result.sort_values("anomaly_score", ascending=False)


# ─────────────────────────────────────────────────────────────────────────────
# 4. segment_clients
# ─────────────────────────────────────────────────────────────────────────────

# Temperature labels ordered from coldest (lowest activity) to hottest.
_TEMP_LABELS: Tuple[str, ...] = ("cold", "cool", "warm", "hot")


def segment_clients(
    individual: pd.DataFrame,
    date: Optional[str] = None,
    n_segments: int = 4,
    method: str = "kmeans",
) -> pd.DataFrame:
    """Cluster clients into behavioural segments.

    Uses the (s, so, sr, x) feature vector — where x = ||s, so, sr|| is the
    overall activity — to cluster clients.  Two clustering backends are
    supported: KMeans (hard assignment) and Gaussian Mixture Model (soft, but
    labels are the MAP component).

    Temperature labels ('cold', 'cool', 'warm', 'hot') are assigned to
    segments ordered by increasing mean activity x, mirroring the
    inverse-temperature metaphor of the Maxwell-Boltzmann model.  This
    assignment is deterministic: if ``n_segments != 4``, labels are
    interpolated from the four anchors or the first ``n_segments`` are used.

    Parameters
    ----------
    individual : pd.DataFrame
        MultiIndex (date, client) frame with columns ('s', 'so', 'sr').
    date : str or None
        If given, only clients active on that date are used for clustering
        (single-day (s, so, sr) and x).  If None, per-client means across all
        dates are used, capturing the client's long-run behaviour.
    n_segments : int
        Number of clusters.  Must be ≥ 2.
    method : {'kmeans', 'gmm'}
        Clustering algorithm.

    Returns
    -------
    pd.DataFrame
        Indexed by *client* with columns:

        * **segment** — integer cluster label (0 … n_segments−1)
        * **temperature** — human-readable label ('cold'/'cool'/'warm'/'hot')
        * **s**, **so**, **sr** — feature values used for clustering
        * **x** — activity value

        A ``segment_profile`` attribute is also set on the returned DataFrame
        as a convenience accessor (a secondary DataFrame with mean s/so/sr/x
        per segment, indexed by temperature label).

    Raises
    ------
    ValueError
        If ``method`` is not in {'kmeans', 'gmm'} or ``n_segments`` < 2.
    KeyError
        If a specific *date* is not present in *individual*.
    """
    if method not in {"kmeans", "gmm"}:
        raise ValueError(f"method must be 'kmeans' or 'gmm', got {method!r}")
    if n_segments < 2:
        raise ValueError(f"n_segments must be ≥ 2, got {n_segments}")

    # ── Build feature DataFrame ──────────────────────────────────────────────
    if date is not None:
        try:
            day_df = individual.loc[date].copy()
        except KeyError:
            raise KeyError(f"Date {date!r} not found in individual index.")
        feats = day_df[list(AXIS_COLS)].copy()
        feats["x"] = np.linalg.norm(feats[list(AXIS_COLS)].to_numpy(), axis=1)
    else:
        # Aggregate per-client means across all dates.
        feats = individual[list(AXIS_COLS)].copy()
        feats["x"] = np.linalg.norm(feats[list(AXIS_COLS)].to_numpy(), axis=1)
        feats = feats.groupby(level="client").mean()

    feature_cols = list(AXIS_COLS) + ["x"]
    X = feats[feature_cols].to_numpy()

    # ── Cluster ──────────────────────────────────────────────────────────────
    if method == "kmeans":
        clust = KMeans(n_clusters=n_segments, random_state=42, n_init="auto")
    else:
        clust = GaussianMixture(n_components=n_segments, random_state=42)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        labels = clust.fit_predict(X)

    # ── Assign temperature labels ────────────────────────────────────────────
    # Build a map from raw cluster label → temperature, ordered by mean x.
    seg_mean_x = (
        pd.Series(labels, name="segment")
        .to_frame()
        .assign(x=feats["x"].to_numpy())
        .groupby("segment")["x"]
        .mean()
        .sort_values()
    )
    # Map the n_segments ordinal ranks to the _TEMP_LABELS palette.
    n = len(seg_mean_x)
    if n <= len(_TEMP_LABELS):
        temp_palette = _TEMP_LABELS[:n]
    else:
        # Repeat labels if more segments than labels
        temp_palette = tuple(_TEMP_LABELS[i % len(_TEMP_LABELS)] for i in range(n))

    seg_to_temp = {seg: temp for seg, temp in zip(seg_mean_x.index, temp_palette)}

    # ── Assemble output ──────────────────────────────────────────────────────
    out = feats[feature_cols].copy()
    out["segment"] = labels
    out["temperature"] = out["segment"].map(seg_to_temp)
    out.index.name = "client"

    # ── Segment profile table ────────────────────────────────────────────────
    profile = (
        out.groupby("temperature")[feature_cols]
        .mean()
        .reindex([t for t in _TEMP_LABELS if t in out["temperature"].unique()])
    )
    profile.index.name = "temperature"

    # Attach the profile as an attribute for easy inspection.
    out.attrs["segment_profile"] = profile

    return out[["segment", "temperature"] + feature_cols]


# ─────────────────────────────────────────────────────────────────────────────
# 5. temperature_label_from_beta
# ─────────────────────────────────────────────────────────────────────────────

def temperature_label_from_beta(
    beta: float,
    reference_betas: Union[np.ndarray, Sequence[float]],
) -> str:
    """Classify a date's inverse-temperature β into a temperature label.

    The modified Maxwell-Boltzmann model's parameter β plays the role of an
    inverse temperature: high β → sharply peaked distribution around low
    activity ('cold' population); low β → broader, higher-energy distribution
    with more high-activity clients ('hot' population).

    The paper reports a Pearson correlation of ρ ≈ −0.57 between β and mean
    daily activity x̄, confirming this inverse relationship.

    Classification is based on the percentile rank of *beta* within the
    *reference_betas* distribution:

    * percentile ≤ 20 → **'hot'**   (very low β, high activity)
    * percentile ≤ 40 → **'warm'**
    * percentile ≤ 60 → **'cool'**
    * percentile  > 60 → **'cold'**  (high β, low activity)

    The four-bucket thresholds mirror the segment temperature labels in
    :func:`segment_clients` and can be adjusted by subclassing or patching
    ``anomaly._BETA_THRESHOLDS``.

    Parameters
    ----------
    beta : float
        The β estimate for the date being evaluated.
    reference_betas : array-like of float
        Historical β values forming the empirical reference distribution.
        Should contain at least a few dozen observations for reliable
        percentile estimates.

    Returns
    -------
    str
        One of ``'hot'``, ``'warm'``, ``'cool'``, ``'cold'``.

    Notes
    -----
    * β is **inversely** related to consumer activity: ρ ≈ −0.57 (paper).
    * A date with unusually low β (high percentile rank in the inverted sense)
      corresponds to an unusually energetic / active population.
    """
    ref = np.asarray(reference_betas, dtype=float)
    ref = ref[np.isfinite(ref)]
    if ref.size == 0:
        raise ValueError("reference_betas contains no finite values.")

    # Percentile of beta within the reference distribution.
    # Low beta → low percentile rank → hot.
    pct = float(np.mean(ref <= beta) * 100.0)

    if pct <= 20.0:
        return "hot"
    elif pct <= 40.0:
        return "warm"
    elif pct <= 60.0:
        return "cool"
    else:
        return "cold"


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")

    import sys

    from data_schema import make_synthetic_individual, SyntheticConfig

    print("=" * 65)
    print("anomaly.py — smoke test")
    print("=" * 65)

    # ── 1. Generate synthetic data ───────────────────────────────────────────
    cfg = SyntheticConfig(n_clients=700, start="2019-01-01", end="2019-06-30", seed=3)
    print(f"\n[1] Generating synthetic individual ({cfg.n_clients} clients, "
          f"{cfg.start} → {cfg.end}) …")
    individual = make_synthetic_individual(cfg)
    print(f"    individual: {len(individual):,} rows, "
          f"{individual.index.get_level_values('date').nunique()} dates")

    # ── 2. Pick a date with enough clients ───────────────────────────────────
    date_counts = individual.groupby(level="date").size()
    good_dates = date_counts[date_counts >= 100]
    if good_dates.empty:
        print("  No date with ≥100 clients found; picking the largest date.")
        ref_date = date_counts.idxmax().strftime("%Y-%m-%d")
    else:
        # Pick the median-count date for a representative sample.
        ref_date = good_dates.index[len(good_dates) // 2].strftime("%Y-%m-%d")
    print(f"    Reference date: {ref_date} ({date_counts[ref_date]:,} clients)")

    # ── 3. Fit reference distribution ────────────────────────────────────────
    print(f"\n[2] Fitting reference distribution (method='mls') …")
    params = fit_reference_distribution(individual, ref_date, method="mls")
    print(f"    Fitted params: {params}")

    # ── 4. detect_anomalies ──────────────────────────────────────────────────
    print(f"\n[3] Detecting anomalies (quantile=0.99) …")
    anomaly_df = detect_anomalies(individual, ref_date, method="mls", quantile=0.99)
    n_anom = int(anomaly_df["is_anomaly"].sum())
    n_total = len(anomaly_df)
    print(f"    Anomalies: {n_anom} / {n_total} clients "
          f"({100 * n_anom / max(n_total, 1):.1f}%)")
    print("\n    Top 5 most anomalous clients:")
    print(anomaly_df.head(5).to_string())

    # ── 5. segment_clients — specific date ───────────────────────────────────
    print(f"\n[4] Segmenting clients on {ref_date} (kmeans, n=4) …")
    seg_km = segment_clients(individual, date=ref_date, n_segments=4, method="kmeans")
    print("\n    Segment counts:")
    print(seg_km.groupby("temperature").size().to_string())
    print("\n    Segment profile (KMeans):")
    print(seg_km.attrs["segment_profile"].to_string())

    # ── 6. segment_clients — all dates, GMM ──────────────────────────────────
    print(f"\n[5] Segmenting clients across ALL dates (gmm, n=4) …")
    seg_gmm = segment_clients(individual, date=None, n_segments=4, method="gmm")
    print("\n    Segment counts:")
    print(seg_gmm.groupby("temperature").size().to_string())
    print("\n    Segment profile (GMM):")
    print(seg_gmm.attrs["segment_profile"].to_string())

    # ── 7. temperature_label_from_beta ───────────────────────────────────────
    print(f"\n[6] temperature_label_from_beta demo …")
    # Collect beta values for all fittable dates (sample 10 dates for speed).
    sample_dates = good_dates.index[
        np.linspace(0, len(good_dates) - 1, min(10, len(good_dates))).astype(int)
    ]
    betas = []
    for d in sample_dates:
        try:
            p = fit_reference_distribution(individual, d.strftime("%Y-%m-%d"), method="mls")
            betas.append(p["beta"])
        except Exception:
            pass

    if len(betas) >= 3:
        ref_betas = np.array(betas)
        current_beta = params["beta"]
        lbl = temperature_label_from_beta(current_beta, ref_betas)
        print(f"    Reference betas (n={len(ref_betas)}): "
              f"min={ref_betas.min():.4f}, max={ref_betas.max():.4f}, "
              f"mean={ref_betas.mean():.4f}")
        print(f"    Current date beta={current_beta:.4f} → label: '{lbl}'")
    else:
        print("    Not enough beta samples for demo; skipping.")

    print("\n" + "=" * 65)
    print("Smoke test PASSED")
    print("=" * 65)
