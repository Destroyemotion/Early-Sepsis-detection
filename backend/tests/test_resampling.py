"""Tests for the high-frequency -> hourly reconciliation in api/resampling.py.

These depend only on numpy/pandas (no FastAPI, no MongoDB, no running server),
which is why the resampling logic lives in its own module.
"""

from __future__ import annotations

import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from api.resampling import (
    HOUR_FIELD,
    ICULOS_FIELD,
    ID_FIELD,
    TS_FIELD,
    hourly_coverage,
    resample_to_hourly,
)

BASE = datetime(2026, 8, 22, 0, 0, 0)


def _vitals_every_5_min(hours: int, start: datetime = BASE, hr_start: float = 80.0):
    """One HR/SBP sample every 5 minutes; HR climbs by 1 bpm per sample."""
    rows = []
    n = hours * 12
    for i in range(n):
        rows.append({
            TS_FIELD: start + timedelta(minutes=5 * i),
            "HR": hr_start + i,
            "SBP": 120.0,
        })
    return rows


# --------------------------------------------------------------------------- #
# Hourly aggregation of high-frequency vitals                                  #
# --------------------------------------------------------------------------- #
def test_vitals_are_averaged_within_the_hour():
    # 12 samples in hour 0: HR = 80..91 -> mean 85.5
    out = resample_to_hourly(_vitals_every_5_min(hours=1), patient_id="p1")
    assert len(out) == 1
    assert out["HR"].iloc[0] == pytest.approx(85.5)
    assert out["SBP"].iloc[0] == pytest.approx(120.0)


def test_each_hour_gets_its_own_mean():
    out = resample_to_hourly(_vitals_every_5_min(hours=3), patient_id="p1")
    assert len(out) == 3
    # hour 1 -> samples 12..23 -> HR 92..103 -> mean 97.5
    assert out["HR"].iloc[1] == pytest.approx(97.5)
    # hour 2 -> samples 24..35 -> HR 104..115 -> mean 109.5
    assert out["HR"].iloc[2] == pytest.approx(109.5)


def test_grid_is_strict_and_gapless_across_missing_hours():
    """A 4-hour silence must produce empty hourly rows, not a compressed index."""
    readings = [
        {TS_FIELD: BASE, "HR": 80.0},
        {TS_FIELD: BASE + timedelta(hours=5), "HR": 130.0},
    ]
    out = resample_to_hourly(readings, patient_id="p1")
    assert len(out) == 6                       # hours 0..5 inclusive
    assert out[HOUR_FIELD].tolist() == [0, 1, 2, 3, 4, 5]
    # Unobserved vital-hours stay NaN (the models handle missing natively).
    assert out["HR"].iloc[1:5].isna().all()
    assert out["HR"].iloc[0] == pytest.approx(80.0)
    assert out["HR"].iloc[5] == pytest.approx(130.0)


def test_bins_align_to_clock_hours():
    """Ingestion starting mid-hour must not shift the grid off the clock."""
    out = resample_to_hourly(
        [{TS_FIELD: BASE + timedelta(minutes=37), "HR": 88.0}], patient_id="p1"
    )
    assert out[TS_FIELD].iloc[0] == pd.Timestamp(BASE)  # floored to 00:00


def test_agg_overrides_select_clinical_extremes():
    readings = [
        {TS_FIELD: BASE + timedelta(minutes=0), "HR": 80.0, "SBP": 130.0},
        {TS_FIELD: BASE + timedelta(minutes=30), "HR": 140.0, "SBP": 70.0},
    ]
    out = resample_to_hourly(
        readings, patient_id="p1", agg_overrides={"HR": "max", "SBP": "min"}
    )
    assert out["HR"].iloc[0] == pytest.approx(140.0)   # worst tachycardia
    assert out["SBP"].iloc[0] == pytest.approx(70.0)   # worst hypotension


# --------------------------------------------------------------------------- #
# Sparse labs: last-in-hour, then bounded forward-fill                         #
# --------------------------------------------------------------------------- #
def test_lab_uses_last_value_in_the_hour():
    readings = [
        {TS_FIELD: BASE + timedelta(minutes=5), "Lactate": 1.0},
        {TS_FIELD: BASE + timedelta(minutes=50), "Lactate": 4.2},  # later wins
    ]
    out = resample_to_hourly(readings, patient_id="p1")
    assert out["Lactate"].iloc[0] == pytest.approx(4.2)


def test_lab_forward_fills_between_4_hourly_draws():
    """A 4-hourly lab must be carried across the intervening hours."""
    readings = [
        {TS_FIELD: BASE, "Lactate": 2.5},
        {TS_FIELD: BASE + timedelta(hours=4), "Lactate": 3.9},
    ]
    out = resample_to_hourly(readings, patient_id="p1")
    assert out["Lactate"].tolist() == pytest.approx([2.5, 2.5, 2.5, 2.5, 3.9])


def test_lab_ffill_expires_after_the_cutoff():
    """A 30-hour-old lactate must NOT be presented as current."""
    readings = [
        {TS_FIELD: BASE, "Lactate": 2.5},
        {TS_FIELD: BASE + timedelta(hours=30), "HR": 95.0},  # forces a long grid
    ]
    out = resample_to_hourly(readings, patient_id="p1", lab_ffill_limit_hours=24)
    lactate = out["Lactate"]
    assert lactate.iloc[0] == pytest.approx(2.5)
    assert lactate.iloc[24] == pytest.approx(2.5)   # still within 24 h
    assert lactate.iloc[25:].isna().all()          # expired beyond the cutoff


def test_zero_ffill_limit_disables_carry_forward():
    readings = [
        {TS_FIELD: BASE, "Lactate": 2.5},
        {TS_FIELD: BASE + timedelta(hours=2), "HR": 90.0},
    ]
    out = resample_to_hourly(readings, patient_id="p1", lab_ffill_limit_hours=0)
    assert out["Lactate"].iloc[1:].isna().all()


def test_twelve_hourly_lab_is_carried_forward():
    readings = [{TS_FIELD: BASE, "Bilirubin_total": 1.8}] + [
        {TS_FIELD: BASE + timedelta(hours=h), "HR": 90.0} for h in range(1, 13)
    ]
    out = resample_to_hourly(readings, patient_id="p1")
    assert out["Bilirubin_total"].iloc[:13].notna().all()


# --------------------------------------------------------------------------- #
# No lookahead                                                                 #
# --------------------------------------------------------------------------- #
def test_future_readings_do_not_change_earlier_hours():
    """Appending later data must leave already-computed hours byte-identical."""
    early = _vitals_every_5_min(hours=3)
    late = early + [
        {TS_FIELD: BASE + timedelta(hours=3, minutes=5), "HR": 999.0, "SBP": 40.0}
    ]

    out_early = resample_to_hourly(early, patient_id="p1")
    out_late = resample_to_hourly(late, patient_id="p1")

    pd.testing.assert_frame_equal(out_early, out_late.iloc[: len(out_early)])


# --------------------------------------------------------------------------- #
# Time bookkeeping, identifiers, demographics                                  #
# --------------------------------------------------------------------------- #
def test_hour_and_iculos_columns():
    out = resample_to_hourly(_vitals_every_5_min(hours=4), patient_id="p42")
    assert out[HOUR_FIELD].tolist() == [0, 1, 2, 3]
    assert out[ICULOS_FIELD].tolist() == [1, 2, 3, 4]   # PhysioNet starts at 1
    assert (out[ID_FIELD] == "p42").all()


def test_demographics_are_broadcast():
    out = resample_to_hourly(
        _vitals_every_5_min(hours=2),
        patient_id="p1",
        demographics={"Age": 71.0, "Gender": 1, "HospAdmTime": -4.5},
    )
    assert (out["Age"] == 71.0).all()
    assert (out["Gender"] == 1).all()
    assert (out["HospAdmTime"] == -4.5).all()


# --------------------------------------------------------------------------- #
# Robustness                                                                   #
# --------------------------------------------------------------------------- #
def test_empty_input_returns_empty_frame():
    out = resample_to_hourly([], patient_id="p1")
    assert out.empty
    assert HOUR_FIELD in out.columns   # well-formed, not None


def test_raw_mongo_documents_with_meta_are_accepted():
    """Motor documents carry `meta` (and possibly `_id`); both are ignored."""
    docs = [
        {TS_FIELD: BASE, "meta": {"patient_id": "p1"}, "HR": 80.0},
        {TS_FIELD: BASE + timedelta(minutes=30), "meta": {"patient_id": "p1"}, "HR": 90.0},
    ]
    out = resample_to_hourly(docs, patient_id="p1")
    assert out["HR"].iloc[0] == pytest.approx(85.0)
    assert "meta" not in out.columns


def test_timezone_aware_and_naive_timestamps_coexist():
    """Mixed offsets must not raise and must order correctly."""
    docs = [
        {TS_FIELD: "2026-08-22T00:10:00+00:00", "HR": 80.0},
        {TS_FIELD: "2026-08-22T05:40:00+05:30", "HR": 100.0},  # == 00:10 UTC
    ]
    out = resample_to_hourly(docs, patient_id="p1")
    assert len(out) == 1
    assert out["HR"].iloc[0] == pytest.approx(90.0)


def test_unparseable_timestamps_are_dropped_not_fatal():
    docs = [
        {TS_FIELD: BASE, "HR": 80.0},
        {TS_FIELD: "not-a-date", "HR": 500.0},
    ]
    out = resample_to_hourly(docs, patient_id="p1")
    assert out["HR"].iloc[0] == pytest.approx(80.0)


def test_out_of_order_readings_are_sorted():
    docs = [
        {TS_FIELD: BASE + timedelta(hours=2), "HR": 100.0},
        {TS_FIELD: BASE, "HR": 80.0},
    ]
    out = resample_to_hourly(docs, patient_id="p1")
    assert out[TS_FIELD].is_monotonic_increasing
    assert out["HR"].iloc[0] == pytest.approx(80.0)


def test_missing_timestamp_column_raises():
    with pytest.raises(KeyError):
        resample_to_hourly([{"HR": 80.0}], patient_id="p1")


def test_negative_ffill_limit_raises():
    with pytest.raises(ValueError):
        resample_to_hourly(
            _vitals_every_5_min(1), patient_id="p1", lab_ffill_limit_hours=-1
        )


def test_legacy_uppercase_rule_alias_is_warning_free():
    """`rule='1H'` (classic pandas) must work without a FutureWarning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        out = resample_to_hourly(_vitals_every_5_min(hours=2), rule="1H", patient_id="p1")
    assert len(out) == 2


def test_coverage_reports_observation_density():
    readings = [
        {TS_FIELD: BASE, "HR": 80.0},
        {TS_FIELD: BASE + timedelta(hours=1), "HR": 90.0},
        {TS_FIELD: BASE + timedelta(hours=2)},          # no measurements
        {TS_FIELD: BASE + timedelta(hours=3), "HR": 95.0},
    ]
    out = resample_to_hourly(readings, patient_id="p1")
    cov = hourly_coverage(out)
    assert cov["HR"] == pytest.approx(0.75)   # 3 of 4 hours observed


# --------------------------------------------------------------------------- #
# Parity with the offline feature pipeline                                     #
# --------------------------------------------------------------------------- #
def test_output_feeds_build_feature_matrix_and_yields_expected_names():
    """The resampled frame must produce the exact columns the model expects."""
    from src.config import FeaturesConfig
    from src.data import LABEL_COL
    from src.features import build_feature_matrix

    hourly = resample_to_hourly(
        _vitals_every_5_min(hours=14),
        patient_id="p1",
        demographics={"Age": 65.0, "Gender": 1, "HospAdmTime": -2.0},
    )
    frame = hourly.drop(columns=[TS_FIELD])
    # build_feature_matrix expects a label column; at serving time this is a
    # placeholder, and it is excluded from the feature matrix by construction.
    frame[LABEL_COL] = 0

    X, _, groups, names = build_feature_matrix(frame, FeaturesConfig())

    assert "HR_roll3_max" in names          # the exact name from the prompt
    assert "Lactate_roll12_mean" in names
    assert "ShockIndex" in names
    assert LABEL_COL not in names           # label never leaks into features
    assert ID_FIELD not in names            # nor does the grouping key
    assert len(X) == len(hourly)
    assert (groups == "p1").all()


def test_feature_vector_is_identical_regardless_of_which_signals_arrived():
    """The invariant that protects serving.

    A patient whose labs have not been drawn yet must still produce the same
    feature columns, in the same order, as a fully-monitored patient -- a
    trained LightGBM model expects a fixed-width, fixed-order input.
    """
    from src.config import FeaturesConfig
    from src.data import LABEL_COL
    from src.features import build_feature_matrix

    def _names(readings, pid):
        hourly = resample_to_hourly(readings, patient_id=pid)
        frame = hourly.drop(columns=[TS_FIELD])
        frame[LABEL_COL] = 0
        return build_feature_matrix(frame, FeaturesConfig())[3]

    vitals_only = _vitals_every_5_min(hours=13)
    fully_monitored = vitals_only + [
        {TS_FIELD: BASE, "Lactate": 2.1, "WBC": 14.0, "Creatinine": 1.3,
         "Platelets": 180.0, "Bilirubin_total": 1.1, "DBP": 70.0,
         "Temp": 38.4, "O2Sat": 94.0, "Resp": 22.0},
    ]

    sparse_names = _names(vitals_only, "p_sparse")
    rich_names = _names(fully_monitored, "p_rich")

    assert sparse_names == rich_names, (
        "feature vector differs between a sparsely- and fully-monitored "
        "patient; the model would receive mismatched input"
    )

