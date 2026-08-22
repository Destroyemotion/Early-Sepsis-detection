"""Tests for leakage-safe feature engineering (numpy/pandas only).

Focus: the clinically critical invariants -- forward-fill never looks backward
or past its cutoff, domain features are computed correctly, and rolling windows
are strictly backward-looking.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src import data as D
from src import features as F
from src.config import FeaturesConfig


# --------------------------------------------------------------------------- #
# Forward-fill with cutoff                                                     #
# --------------------------------------------------------------------------- #
def test_ffill_expires_after_cutoff():
    df = pd.DataFrame(
        {D.ID_COL: 0, D.HOUR_COL: range(6),
         "Lactate": [2.0, np.nan, np.nan, np.nan, np.nan, np.nan]}
    )
    out = F.forward_fill_with_cutoff(df, ["Lactate"], cutoff_hours=3)
    vals = out["Lactate"].tolist()
    assert vals[0] == 2.0
    assert vals[1] == 2.0 and vals[2] == 2.0 and vals[3] == 2.0  # within cutoff
    assert math.isnan(vals[4]) and math.isnan(vals[5])           # expired


def test_ffill_never_backfills():
    df = pd.DataFrame(
        {D.ID_COL: 0, D.HOUR_COL: range(4), "WBC": [np.nan, np.nan, 5.0, np.nan]}
    )
    out = F.forward_fill_with_cutoff(df, ["WBC"], cutoff_hours=24)
    vals = out["WBC"].tolist()
    assert math.isnan(vals[0]) and math.isnan(vals[1])  # no value carried backward
    assert vals[2] == 5.0 and vals[3] == 5.0            # forward only


def test_ffill_isolated_per_patient():
    df = pd.DataFrame(
        {D.ID_COL: [0, 0, 1, 1], D.HOUR_COL: [0, 1, 0, 1],
         "Creatinine": [1.0, np.nan, np.nan, 2.0]}
    )
    out = F.forward_fill_with_cutoff(df, ["Creatinine"], cutoff_hours=24)
    vals = out.sort_values([D.ID_COL, D.HOUR_COL])["Creatinine"].tolist()
    # Patient 0's value must not leak into patient 1's first (still-NaN) hour.
    assert vals[0] == 1.0 and vals[1] == 1.0
    assert math.isnan(vals[2]) and vals[3] == 2.0


# --------------------------------------------------------------------------- #
# Domain features                                                              #
# --------------------------------------------------------------------------- #
def test_domain_features_values():
    df = pd.DataFrame(
        {D.ID_COL: 0, D.HOUR_COL: [0],
         "HR": [100.0], "SBP": [100.0], "DBP": [70.0]}
    )
    out = F.add_domain_features(df)
    assert out[F.SHOCK_INDEX].iloc[0] == pytest.approx(1.0)          # 100/100
    assert out[F.PULSE_PRESSURE].iloc[0] == pytest.approx(30.0)      # 100-70
    assert out[F.MAP_COL].iloc[0] == pytest.approx((100 + 2 * 70) / 3)  # 80.0


def test_shock_index_guards_zero_sbp():
    df = pd.DataFrame(
        {D.ID_COL: 0, D.HOUR_COL: [0, 1],
         "HR": [90.0, 90.0], "SBP": [0.0, 120.0], "DBP": [60.0, 60.0]}
    )
    out = F.add_domain_features(df)
    assert math.isnan(out[F.SHOCK_INDEX].iloc[0])                   # divide-by-zero -> NaN
    assert out[F.SHOCK_INDEX].iloc[1] == pytest.approx(90.0 / 120.0)


def test_map_filled_only_where_missing():
    df = pd.DataFrame(
        {D.ID_COL: 0, D.HOUR_COL: [0, 1],
         "SBP": [120.0, 120.0], "DBP": [60.0, 60.0], "MAP": [95.0, np.nan]}
    )
    out = F.add_domain_features(df)
    assert out[F.MAP_COL].iloc[0] == 95.0                          # existing value kept
    assert out[F.MAP_COL].iloc[1] == pytest.approx((120 + 120) / 3)  # NaN filled


# --------------------------------------------------------------------------- #
# Rolling windows: correctness + backward-only                                 #
# --------------------------------------------------------------------------- #
def _toy_frame(hr_values):
    n = len(hr_values)
    return pd.DataFrame(
        {D.ID_COL: 0, D.HOUR_COL: np.arange(n), D.LABEL_COL: 0,
         "HR": np.asarray(hr_values, dtype=float),
         "SBP": 100.0, "DBP": 70.0}
    )


def _rolling_only_cfg():
    return FeaturesConfig(
        ffill_cutoff_hours=24,
        rolling_windows=[3],
        rolling_aggs=["mean", "min", "max", "std", "delta", "slope"],
        lab_columns=[],
        vital_columns=["HR", "SBP", "DBP"],
        dynamic_columns=["HR"],
        demographic_columns=[],
    )


def test_rolling_delta_and_slope_are_backward():
    # HR increases by exactly 1.0 each hour: delta over w=3 is 2.0, slope 1.0/hr.
    frame = _toy_frame(np.arange(10, 20.0))
    X, _, _, _ = F.build_feature_matrix(frame, _rolling_only_cfg())
    assert X["HR_roll3_delta"].iloc[5] == pytest.approx(2.0)
    assert X["HR_roll3_slope"].iloc[5] == pytest.approx(1.0)
    assert X["HR_roll3_max"].iloc[5] == pytest.approx(15.0)  # value at hour 5
    # First row has no history -> delta/slope undefined (NaN).
    assert math.isnan(X["HR_roll3_delta"].iloc[0])


def test_rolling_has_no_future_leakage():
    """Perturbing a future row must not change any earlier row's features."""
    cfg = _rolling_only_cfg()
    base = _toy_frame([10, 11, 12, 13, 14, 15, 16, 17, 18, 19])
    X_base, _, _, _ = F.build_feature_matrix(base, cfg)

    perturbed = base.copy()
    perturbed.loc[9, "HR"] = 999.0  # change only the LAST hour
    X_pert, _, _, _ = F.build_feature_matrix(perturbed, cfg)

    # Every row before the perturbation must be byte-for-byte identical.
    pd.testing.assert_frame_equal(X_base.iloc[:9], X_pert.iloc[:9])
    # And the last row's features DID change (sanity: the perturbation matters).
    assert not X_base.iloc[9].equals(X_pert.iloc[9])


def test_rolling_max_is_trailing():
    # A spike at hour 4 must not appear in the rolling max at hour 3.
    frame = _toy_frame([10, 10, 10, 10, 500, 10, 10])
    X, _, _, _ = F.build_feature_matrix(frame, _rolling_only_cfg())
    assert X["HR_roll3_max"].iloc[3] == pytest.approx(10.0)     # before spike
    assert X["HR_roll3_max"].iloc[4] == pytest.approx(500.0)    # spike enters now


# --------------------------------------------------------------------------- #
# Feature-matrix hygiene                                                       #
# --------------------------------------------------------------------------- #
def test_feature_matrix_excludes_identifiers_and_label():
    df = D.generate_synthetic_dataset(n_patients=15, sepsis_prevalence=0.3,
                                      min_hours=6, max_hours=16, seed=11)
    X, y, groups, names = F.build_feature_matrix(df, FeaturesConfig())
    for forbidden in (D.ID_COL, D.HOUR_COL, D.LABEL_COL, D.ONSET_COL):
        assert forbidden not in names
    assert len(X) == len(y) == len(groups)
    assert set(y.unique()).issubset({0, 1})
