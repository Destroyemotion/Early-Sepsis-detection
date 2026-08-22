"""Leakage-safe feature engineering.

Every transformation here is **strictly backward-looking** and **grouped by
patient**, so no information from a patient's future -- or from any other
patient -- can enter the feature for a given hour. Concretely:

- Forward-fill carries the *last observed* lab value forward, never backward,
  and only up to a configurable cutoff (:func:`forward_fill_with_cutoff`).
- Rolling aggregations use trailing windows that include the current hour and
  earlier hours only -- ``center=False`` semantics via pandas ``rolling``
  (:func:`add_rolling_features`).
- ``delta`` / ``slope`` compare the current value against the value at the
  *start* of the trailing window (a past row), computed with a within-patient
  ``shift``.

Remaining missing values are intentionally **not** imputed: XGBoost
(``tree_method="hist"``) and LightGBM both consume NaNs natively and learn an
optimal default split direction, which is more informative than a mean-fill.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import FeaturesConfig
from .data import HOUR_COL, ID_COL, LABEL_COL, NON_FEATURE_COLUMNS

logger = logging.getLogger(__name__)

# Domain-derived feature names.
SHOCK_INDEX = "ShockIndex"
PULSE_PRESSURE = "PulsePressure"
MAP_COL = "MAP"


# --------------------------------------------------------------------------- #
# Forward-fill with cutoff                                                     #
# --------------------------------------------------------------------------- #
def _ffill_column_with_cutoff(s: pd.Series, cutoff_hours: int) -> pd.Series:
    """Forward-fill one already-time-ordered series, expiring stale carries.

    A value is carried forward at most ``cutoff_hours`` rows past its last real
    observation; beyond that the cell reverts to NaN. Rows before the first
    observation stay NaN.
    """
    values = s.to_numpy(dtype=float)
    n = values.shape[0]
    idx = np.arange(n)
    valid = ~np.isnan(values)

    # Position of the most recent real observation at or before each row.
    last_pos = np.where(valid, idx, np.nan)
    last_pos = pd.Series(last_pos).ffill().to_numpy()

    filled = s.ffill().to_numpy(dtype=float)
    gap = idx - last_pos  # hours since last real observation
    expired = np.isnan(last_pos) | (gap > cutoff_hours)
    filled[expired] = np.nan
    return pd.Series(filled, index=s.index)


def forward_fill_with_cutoff(
    df: pd.DataFrame,
    columns: Sequence[str],
    cutoff_hours: int,
    id_col: str = ID_COL,
) -> pd.DataFrame:
    """Per-patient forward-fill of sparse columns with a staleness cutoff.

    Parameters
    ----------
    df:
        Long-format frame sorted by ``id_col`` then time.
    columns:
        Columns to fill (missing columns are silently skipped with a warning).
    cutoff_hours:
        Maximum number of hours a value may be carried forward.
    """
    if cutoff_hours < 0:
        raise ValueError("cutoff_hours must be >= 0.")

    present = [c for c in columns if c in df.columns]
    missing = set(columns) - set(present)
    if missing:
        logger.warning("forward_fill: columns not in frame, skipped: %s", sorted(missing))
    if not present:
        return df

    out = df.copy()
    grouped = out.groupby(id_col, sort=False)
    for col in present:
        out[col] = grouped[col].transform(
            lambda s: _ffill_column_with_cutoff(s, cutoff_hours)
        )
    logger.debug("Forward-filled %d columns with cutoff=%dh.", len(present), cutoff_hours)
    return out


# --------------------------------------------------------------------------- #
# Domain features                                                              #
# --------------------------------------------------------------------------- #
def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add Shock Index, Pulse Pressure and (if absent/partial) MAP.

    - Shock Index = HR / SBP (undefined where SBP <= 0 -> NaN).
    - Pulse Pressure = SBP - DBP.
    - MAP = (SBP + 2*DBP) / 3, created if missing and used to fill any NaN MAP.

    Each feature is only created when its constituent columns exist.
    """
    out = df.copy()

    if {"HR", "SBP"}.issubset(out.columns):
        sbp_safe = out["SBP"].where(out["SBP"] > 0)
        out[SHOCK_INDEX] = out["HR"] / sbp_safe
    else:
        logger.warning("ShockIndex skipped: requires HR and SBP.")

    if {"SBP", "DBP"}.issubset(out.columns):
        out[PULSE_PRESSURE] = out["SBP"] - out["DBP"]
    else:
        logger.warning("PulsePressure skipped: requires SBP and DBP.")

    if {"SBP", "DBP"}.issubset(out.columns):
        map_formula = (out["SBP"] + 2.0 * out["DBP"]) / 3.0
        if MAP_COL not in out.columns:
            out[MAP_COL] = map_formula
        else:
            out[MAP_COL] = out[MAP_COL].fillna(map_formula)
    elif MAP_COL not in out.columns:
        logger.warning("MAP absent and cannot be derived (needs SBP and DBP).")

    return out


# --------------------------------------------------------------------------- #
# Trailing rolling-window features                                             #
# --------------------------------------------------------------------------- #
def add_rolling_features(
    df: pd.DataFrame,
    columns: Sequence[str],
    windows: Sequence[int],
    aggs: Sequence[str],
    id_col: str = ID_COL,
) -> Tuple[pd.DataFrame, List[str]]:
    """Add per-patient trailing (backward-only) rolling aggregations.

    For each ``col`` x ``window`` x ``agg`` a new column
    ``{col}_roll{window}_{agg}`` is created. Supported aggs:

    - ``mean``/``min``/``max``/``std`` -- trailing window statistics
      (``min_periods=1``; ``std`` needs >=2 points else NaN).
    - ``delta`` -- current value minus the value at the window start
      (``value[t] - value[t-(window-1)]``).
    - ``slope`` -- ``delta`` divided by ``(window-1)`` (per-hour rate of change).

    Returns the augmented frame and the list of newly created column names.
    """
    present = [c for c in columns if c in df.columns]
    missing = set(columns) - set(present)
    if missing:
        logger.warning("rolling: columns not in frame, skipped: %s", sorted(missing))

    out = df.copy()
    new_cols: List[str] = []
    new_data: dict[str, pd.Series] = {}
    grouped = out.groupby(id_col, sort=False)

    for col in present:
        g = grouped[col]
        for w in windows:
            roll = g.rolling(window=w, min_periods=1)
            for agg in aggs:
                name = f"{col}_roll{w}_{agg}"
                if agg == "mean":
                    series = roll.mean()
                elif agg == "min":
                    series = roll.min()
                elif agg == "max":
                    series = roll.max()
                elif agg == "std":
                    series = roll.std()
                elif agg in ("delta", "slope"):
                    # Value at window start is (w-1) rows back within the patient.
                    start_val = g.shift(w - 1)
                    delta = out[col] - start_val
                    series = delta if agg == "delta" else delta / float(w - 1)
                    new_data[name] = series
                    new_cols.append(name)
                    continue
                else:  # pragma: no cover - guarded by config validation
                    raise ValueError(f"Unsupported rolling agg: {agg!r}")

                # rolling() returns a (group, index) MultiIndex; drop the group
                # level and realign to the original row order.
                new_data[name] = series.reset_index(level=0, drop=True).sort_index()
                new_cols.append(name)

    # Attach all new columns in a single concat to avoid frame fragmentation.
    if new_data:
        out = pd.concat([out, pd.DataFrame(new_data, index=out.index)], axis=1)

    logger.debug("Added %d rolling features (%d cols x %d windows).",
                 len(new_cols), len(present), len(windows))
    return out, new_cols


# --------------------------------------------------------------------------- #
# Orchestration                                                                #
# --------------------------------------------------------------------------- #
def build_feature_matrix(
    df: pd.DataFrame,
    cfg: FeaturesConfig,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, List[str]]:
    """Build the model-ready feature matrix from a raw hourly frame.

    Pipeline: sort by patient/time -> forward-fill sparse labs -> domain
    features -> trailing rolling aggregations -> column selection.

    Returns
    -------
    X : DataFrame
        Feature matrix (may contain NaNs by design).
    y : Series
        Binary ``SepsisLabel`` target aligned to ``X``.
    groups : Series
        ``patient_id`` per row, for grouped cross-validation.
    feature_names : list of str
        Ordered feature column names.
    """
    required = {ID_COL, HOUR_COL, LABEL_COL}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input frame missing required columns: {sorted(missing)}")

    # Deterministic temporal ordering is a prerequisite for correctness.
    work = df.sort_values([ID_COL, HOUR_COL]).reset_index(drop=True)

    # 1) Forward-fill sparse labs with staleness cutoff.
    work = forward_fill_with_cutoff(work, cfg.lab_columns, cfg.ffill_cutoff_hours)

    # 2) Domain features.
    work = add_domain_features(work)

    # 3) Trailing rolling aggregations on the dynamic subset.
    work, rolling_cols = add_rolling_features(
        work, cfg.dynamic_columns, cfg.rolling_windows, cfg.rolling_aggs
    )

    # 4) Assemble the ordered feature list from what actually exists.
    base_static = [c for c in cfg.demographic_columns if c in work.columns]
    base_vitals = [c for c in cfg.vital_columns if c in work.columns]
    base_labs = [c for c in cfg.lab_columns if c in work.columns]
    domain = [c for c in (SHOCK_INDEX, PULSE_PRESSURE, MAP_COL) if c in work.columns]

    feature_names: List[str] = []
    seen = set()
    for col in base_static + base_vitals + base_labs + domain + rolling_cols:
        # Never leak identifiers, the label, onset or the raw hour index.
        if col in NON_FEATURE_COLUMNS:
            continue
        if col not in seen:
            feature_names.append(col)
            seen.add(col)

    if not feature_names:
        raise ValueError("No usable feature columns were produced.")

    X = work[feature_names].copy()
    y = work[LABEL_COL].astype(int).copy()
    groups = work[ID_COL].copy()

    logger.info(
        "Built feature matrix: %d rows x %d features (%.2f%% cells missing).",
        X.shape[0], X.shape[1], 100.0 * X.isna().to_numpy().mean(),
    )
    return X, y, groups, feature_names
