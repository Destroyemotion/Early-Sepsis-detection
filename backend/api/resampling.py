"""Frequency reconciliation: irregular high-frequency readings -> hourly grid.

The sepsis model is trained on **one row per patient-hour** and consumes
trailing rolling features named ``{col}_roll{window}_{agg}`` (e.g.
``HR_roll3_max`` = max over the last 3 *hourly* rows). Live data arrives far
faster than that, and at several different cadences:

===========================================  ==========  ==================
Signal                                       Cadence     Hourly aggregation
===========================================  ==========  ==================
HR, O2Sat, SBP, DBP, MAP, Resp, Temp         ~5 min      ``mean()``
ShockIndex, PulsePressure                    ~10 min     ``mean()``
Lactate, WBC, Platelets, Creatinine          ~4 h        ``last()`` + ffill
Bilirubin_total, BUN, Glucose, ...           ~12 h       ``last()`` + ffill
===========================================  ==========  ==================

This module is deliberately **pure pandas** -- it imports neither FastAPI nor
Motor -- so the aggregation contract can be unit-tested without a database or a
running server. ``api.main`` imports :func:`resample_to_hourly` from here.

Design notes
------------
* **Averaging vs. extremes.** Hourly ``mean()`` is the requested default and it
  denoises the 5-minute stream, but note it also *shrinks variance*: a single
  1-minute hypotensive dip is diluted by eleven neighbouring samples. Because
  the model was trained on instantaneous hourly values, mean-aggregation makes
  serving-time features slightly smoother than training-time ones. Use
  ``agg_overrides`` to experiment with clinically-directional extremes
  (``max`` for HR/Resp, ``min`` for SBP/O2Sat) and compare AUPRC.
* **Missing stays missing.** Hours with no observation are left as ``NaN``
  rather than imputed: XGBoost/LightGBM learn an optimal default split
  direction for missing values. Only *labs* are carried forward, and only for
  a bounded window, so a day-old lactate is never treated as current.
* **No lookahead.** ``resample`` labels each bin by its left edge and
  aggregates only samples inside that bin; ``ffill`` only ever moves values
  forward in time. Nothing here can see the future.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Schema -- kept 1:1 with src/data.py and configs/default.yaml so the frame    #
# produced here drops straight into src.features.build_feature_matrix().      #
# --------------------------------------------------------------------------- #
TS_FIELD: str = "ts"           # raw event timestamp (UTC) stored in MongoDB
ID_FIELD: str = "patient_id"
HOUR_FIELD: str = "hour"       # 0-based hours since the patient's first bin
ICULOS_FIELD: str = "ICULOS"   # PhysioNet convention: hour + 1

#: Continuously monitored vitals (~5 min cadence) -> averaged within the hour.
VITAL_FIELDS: List[str] = ["HR", "O2Sat", "Temp", "SBP", "DBP", "MAP", "Resp"]

#: Derived haemodynamic signals that may also arrive pre-computed (~10 min).
#: NOTE: src.features.add_domain_features() *recomputes* ShockIndex and
#: PulsePressure from the hourly SBP/DBP/HR means. That recomputation is the
#: correct behaviour -- it is what the model saw during training -- so any
#: ingested values here serve as an audit trail, not as model input.
DERIVED_FIELDS: List[str] = ["ShockIndex", "PulsePressure"]

#: Sparse laboratory results (~4 h to ~12 h) -> last value in hour, then ffill.
LAB_FIELDS: List[str] = [
    "Lactate", "WBC", "Creatinine", "Platelets", "Bilirubin_total",
    "BUN", "Glucose", "Potassium", "Hct", "Hgb",
]

#: Static per-patient attributes; supplied separately, broadcast across rows.
DEMOGRAPHIC_FIELDS: List[str] = ["Age", "Gender", "HospAdmTime"]

#: Every field accepted from the wire as a measurement.
MEASUREMENT_FIELDS: List[str] = VITAL_FIELDS + DERIVED_FIELDS + LAB_FIELDS

#: Fields averaged within the hour (vitals + derived signals).
_MEAN_FIELDS: List[str] = VITAL_FIELDS + DERIVED_FIELDS

DEFAULT_RULE: str = "1h"
DEFAULT_LAB_FFILL_HOURS: int = 24

PatientData = Union[pd.DataFrame, Sequence[Mapping[str, Any]]]


# --------------------------------------------------------------------------- #
# pandas compatibility helpers                                                 #
# --------------------------------------------------------------------------- #
def _pandas_version() -> tuple:
    """Return pandas' (major, minor) version, tolerating rc/dev suffixes."""
    parts: List[int] = []
    for chunk in pd.__version__.split(".")[:2]:
        digits = "".join(c for c in chunk if c.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


_PANDAS_GE_22: bool = _pandas_version() >= (2, 2)


def _normalise_rule(rule: str) -> str:
    """Normalise an offset alias so it is warning-free on modern pandas.

    pandas 2.2 deprecated the uppercase ``'H'`` alias in favour of ``'h'``
    (and ``'T'`` in favour of ``'min'``). Callers may pass either form -- e.g.
    the classic ``rule='1H'`` -- and get the right behaviour without a
    ``FutureWarning``.
    """
    if not isinstance(rule, str) or not rule:
        raise ValueError(f"rule must be a non-empty string, got {rule!r}")
    if _PANDAS_GE_22:
        if rule.endswith("H"):
            return rule[:-1] + "h"
        if rule.endswith("T"):
            return rule[:-1] + "min"
    return rule


def _bin_hours(rule: str) -> float:
    """Length of one resample bin, in hours (used to convert ffill limits)."""
    delta = pd.Timedelta(rule)
    hours = delta.total_seconds() / 3600.0
    if hours <= 0:
        raise ValueError(f"rule {rule!r} does not describe a positive duration")
    return hours


# --------------------------------------------------------------------------- #
# Input coercion                                                               #
# --------------------------------------------------------------------------- #
def _records_to_frame(patient_data: PatientData) -> pd.DataFrame:
    """Coerce MongoDB documents (or a DataFrame) into a tidy event frame.

    Accepts raw Motor documents, so keys the model does not care about
    (``_id``, ``meta``, ...) are simply dropped. Timestamps are normalised to
    tz-naive UTC: mixing tz-aware and tz-naive values in one index raises in
    pandas, and downstream feature code only needs monotonic ordering.
    """
    if isinstance(patient_data, pd.DataFrame):
        df = patient_data.copy()
    else:
        records = list(patient_data or [])
        if not records:
            return pd.DataFrame(columns=[TS_FIELD])
        df = pd.DataFrame.from_records(records)

    if df.empty:
        return pd.DataFrame(columns=[TS_FIELD])

    # Locate the timestamp column (accept a few common spellings).
    ts_col = next(
        (c for c in (TS_FIELD, "timestamp", "time", "datetime") if c in df.columns),
        None,
    )
    if ts_col is None:
        raise KeyError(
            f"patient_data must contain a timestamp column "
            f"(one of {TS_FIELD!r}, 'timestamp', 'time', 'datetime'); "
            f"got columns {list(df.columns)}"
        )

    # utc=True yields a tz-aware UTC index even for mixed offsets; dropping the
    # tz afterwards keeps the frame comparable with the offline pipeline.
    ts = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
    bad = int(ts.isna().sum())
    if bad:
        logger.warning("Dropping %d reading(s) with an unparseable timestamp.", bad)
    ts = ts.dt.tz_localize(None)

    # Keep only measurement columns; coerce to float so stray strings become NaN.
    keep = [c for c in MEASUREMENT_FIELDS if c in df.columns]
    out = pd.DataFrame(index=df.index)
    for col in keep:
        out[col] = pd.to_numeric(df[col], errors="coerce")

    out[TS_FIELD] = ts
    out = out.loc[ts.notna()]
    return out.sort_values(TS_FIELD, kind="mergesort").reset_index(drop=True)


def _empty_hourly_frame(columns: Iterable[str]) -> pd.DataFrame:
    """Well-formed empty result so callers never special-case ``None``."""
    frame = pd.DataFrame(columns=list(columns))
    return frame.astype({c: "float64" for c in frame.columns if c != ID_FIELD})


# --------------------------------------------------------------------------- #
# Public API                                                                   #
# --------------------------------------------------------------------------- #
def resample_to_hourly(
    patient_data: PatientData,
    *,
    rule: str = DEFAULT_RULE,
    lab_ffill_limit_hours: int = DEFAULT_LAB_FFILL_HOURS,
    agg_overrides: Optional[Mapping[str, str]] = None,
    demographics: Optional[Mapping[str, Any]] = None,
    patient_id: Optional[str] = None,
    ensure_all_fields: bool = True,
) -> pd.DataFrame:
    """Resample irregular readings onto a strict hourly grid.

    Parameters
    ----------
    patient_data
        Readings for **one** patient: Motor documents (list of dicts) or a
        DataFrame. Must carry a timestamp column; may carry any subset of
        :data:`MEASUREMENT_FIELDS`.
    rule
        pandas offset alias for the target frequency. ``'1h'`` (or the classic
        ``'1H'``) matches the trained model and is the default.
    lab_ffill_limit_hours
        How long a lab result stays clinically "current". Expressed in *hours*
        and converted to bins internally, so it holds for any ``rule``.
        Default 24 h, matching ``features.ffill_cutoff_hours``.
    agg_overrides
        Per-field aggregation overrides, e.g. ``{"SBP": "min", "HR": "max"}``.
        Only applies to vitals/derived signals; labs always use ``last()``.
    demographics
        Static values (``Age``, ``Gender``, ``HospAdmTime``) broadcast to every
        row. Required for full feature parity with training.
    patient_id
        Written into the ``patient_id`` column -- the grouping key every split
        and every rolling window in this project is keyed on.
    ensure_all_fields
        When ``True`` (default) every field in :data:`MEASUREMENT_FIELDS` and
        :data:`DEMOGRAPHIC_FIELDS` is materialised, all-NaN if never observed.
        This keeps the downstream feature vector identical in width and order
        for every patient -- leave it on when serving a trained model.

    Returns
    -------
    pandas.DataFrame
        One row per hour on a gap-free grid, sorted ascending, indexed
        0..n-1, with columns: ``patient_id``, ``hour``, ``ICULOS``, the
        observed vitals/labs, and any demographics. Unobserved vital-hours are
        ``NaN`` by design.

    Notes
    -----
    The returned frame is shaped to be fed directly to
    ``src.features.build_feature_matrix``, which adds the domain features and
    the trailing ``_roll{w}_{agg}`` columns the model expects.
    """
    if lab_ffill_limit_hours < 0:
        raise ValueError("lab_ffill_limit_hours must be >= 0")

    rule = _normalise_rule(rule)
    events = _records_to_frame(patient_data)

    base_columns = [ID_FIELD, HOUR_FIELD, ICULOS_FIELD]
    if events.empty:
        logger.info("resample_to_hourly: no usable readings for patient %s.", patient_id)
        return _empty_hourly_frame(base_columns + MEASUREMENT_FIELDS)

    indexed = events.set_index(TS_FIELD).sort_index()

    # A gapless hourly index for the whole stay. `size()` fills intermediate
    # bins with 0, so this is the authoritative grid even for signals that were
    # never observed.
    grid = indexed.resample(rule).size().index

    present_mean = [c for c in _MEAN_FIELDS if c in indexed.columns]
    present_labs = [c for c in LAB_FIELDS if c in indexed.columns]

    # ---- 1) Vitals / derived: aggregate within each hour (default mean) ---- #
    overrides = dict(agg_overrides or {})
    frames: List[pd.DataFrame] = []
    if present_mean:
        agg_map = {c: overrides.get(c, "mean") for c in present_mean}
        # `resample` bins on clock hours (left-closed, left-labelled), so the
        # grid is deterministic and independent of when ingestion started.
        frames.append(indexed[present_mean].resample(rule).agg(agg_map))

    # ---- 2) Labs: last value in the hour, then bounded forward-fill ------- #
    if present_labs:
        labs = indexed[present_labs].resample(rule).last()
        bin_hours = _bin_hours(rule)
        limit = int(round(lab_ffill_limit_hours / bin_hours))
        if limit >= 1:
            # limit is in *bins*; converted above so the cutoff is real time.
            labs = labs.ffill(limit=limit)
        frames.append(labs)

    hourly = (
        pd.concat(frames, axis=1).reindex(grid)
        if frames
        else pd.DataFrame(index=grid)
    )
    if not frames:
        logger.warning(
            "resample_to_hourly: readings for patient %s contained no known "
            "measurement fields; emitting an all-missing grid.", patient_id,
        )

    hourly = pd.concat(frames, axis=1) if len(frames) > 1 else frames[0]

    # `resample` already guarantees a contiguous grid; assert it cheaply so a
    # regression here fails loudly rather than silently shifting rolling windows.
    hourly = hourly.sort_index()
    if len(hourly) > 1:
        gaps = hourly.index.to_series().diff().dropna().unique()
        expected = pd.Timedelta(rule)
        if not all(g == expected for g in gaps):
            raise AssertionError(
                f"resampled index is not a strict {rule} grid: found gaps {gaps}"
            )

    # ---- 3) Time bookkeeping the offline pipeline expects ----------------- #
    elapsed = (hourly.index - hourly.index[0]) / pd.Timedelta(hours=1)
    hourly[HOUR_FIELD] = np.asarray(elapsed, dtype=float).astype(int)
    hourly[ICULOS_FIELD] = hourly[HOUR_FIELD] + 1  # PhysioNet starts at 1
    hourly[ID_FIELD] = patient_id

    # ---- 4) Static attributes broadcast across the stay ------------------- #
    for field in DEMOGRAPHIC_FIELDS:
        value = (demographics or {}).get(field)
        if value is not None:
            hourly[field] = value

    # ---- 5) Schema completion: guarantee a fixed, ordered column set ------ #
    # Critical for serving. src.features.build_feature_matrix only generates
    # `{col}_roll{w}_{agg}` columns for signals that are *present*, so a patient
    # whose lactate has not been drawn yet would otherwise yield a shorter
    # feature vector than the model was trained on -- a silent shape/order
    # mismatch. Materialising every expected signal as all-NaN keeps the
    # feature vector identical for every patient; the tree models handle the
    # missing values natively.
    if ensure_all_fields:
        for field in MEASUREMENT_FIELDS + DEMOGRAPHIC_FIELDS:
            if field not in hourly.columns:
                hourly[field] = np.nan

    ordered = (
        base_columns
        + [c for c in MEASUREMENT_FIELDS if c in hourly.columns]
        + [c for c in DEMOGRAPHIC_FIELDS if c in hourly.columns]
    )
    # `reset_index(names=...)` needs pandas >= 1.5; rename_axis works everywhere.
    hourly = hourly.rename_axis(TS_FIELD).reset_index()
    result = hourly[[TS_FIELD] + ordered]

    logger.info(
        "resample_to_hourly: patient=%s %d reading(s) -> %d hourly row(s) "
        "[%s .. %s]",
        patient_id, len(events), len(result),
        result[TS_FIELD].iloc[0], result[TS_FIELD].iloc[-1],
    )
    return result.reset_index(drop=True)


def hourly_coverage(hourly: pd.DataFrame) -> Dict[str, float]:
    """Fraction of hourly rows that carry an observation, per column.

    Useful as an ingestion health check: a vital sitting far below 1.0 means
    the device feed is dropping data, which will quietly degrade predictions.
    """
    if hourly.empty:
        return {}
    cols = [c for c in MEASUREMENT_FIELDS if c in hourly.columns]
    return {c: float(hourly[c].notna().mean()) for c in cols}
