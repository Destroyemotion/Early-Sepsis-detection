"""Tests for the no-leakage guarantees of cross-validation and labelling.

The headline invariant -- **no patient_id appears in both train and validation
of any fold** -- is asserted directly on the generated folds. These tests use
scikit-learn's grouped splitters when installed and otherwise the dependency-
free fallback; the invariant must hold either way.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import data as D
from src import features as F
from src import train as T
from src.config import Config, FeaturesConfig


@pytest.fixture(scope="module")
def feature_bundle():
    df = D.generate_synthetic_dataset(
        n_patients=90, sepsis_prevalence=0.12, min_hours=8, max_hours=36, seed=5
    )
    X, y, groups, names = F.build_feature_matrix(df, FeaturesConfig())
    return X, y.to_numpy(), groups.to_numpy(), names


# --------------------------------------------------------------------------- #
# Patient-level split integrity                                                #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("stratified", [True, False])
def test_no_patient_across_folds(feature_bundle, stratified):
    _, y, groups, _ = feature_bundle
    folds = T.make_cv_folds(y, groups, n_splits=5, stratified=stratified, seed=42)
    for i, (train_idx, val_idx) in enumerate(folds):
        train_patients = set(groups[train_idx])
        val_patients = set(groups[val_idx])
        assert train_patients.isdisjoint(val_patients), f"patient leak in fold {i}"


def test_every_row_validated_exactly_once(feature_bundle):
    _, y, groups, _ = feature_bundle
    folds = T.make_cv_folds(y, groups, n_splits=5, stratified=True, seed=42)
    counts = np.zeros(len(y), dtype=int)
    for _, val_idx in folds:
        counts[val_idx] += 1
    assert (counts == 1).all()


def test_folds_partition_all_patients(feature_bundle):
    _, y, groups, _ = feature_bundle
    folds = T.make_cv_folds(y, groups, n_splits=5, stratified=True, seed=42)
    assert len(folds) == 5
    val_patients = set()
    for _, val_idx in folds:
        val_patients |= set(groups[val_idx])
    assert val_patients == set(groups)


def test_more_splits_than_patients_raises():
    y = np.array([0, 1, 0, 1])
    groups = np.array([0, 0, 1, 1])  # only 2 patients
    with pytest.raises(ValueError):
        T.make_cv_folds(y, groups, n_splits=5)


# --------------------------------------------------------------------------- #
# Class-imbalance weighting                                                    #
# --------------------------------------------------------------------------- #
def test_scale_pos_weight_ratio():
    y = np.array([0] * 90 + [1] * 10)
    assert T.compute_scale_pos_weight(y) == pytest.approx(9.0)


def test_scale_pos_weight_no_positive_defaults_one():
    assert T.compute_scale_pos_weight(np.zeros(10, dtype=int)) == 1.0


# --------------------------------------------------------------------------- #
# Label horizon respects the lead time                                         #
# --------------------------------------------------------------------------- #
def test_label_horizon_marks_pre_onset_hours():
    # One septic patient, onset at hour 10.
    df = pd.DataFrame(
        {D.ID_COL: 0, D.HOUR_COL: range(15), D.ONSET_COL: 10.0}
    )
    out6 = D.apply_label_horizon(df, prediction_horizon_hours=6, positive_persists=True)
    # Positive from hour 4 (=10-6) onward.
    assert out6[D.LABEL_COL].tolist()[:4] == [0, 0, 0, 0]
    assert out6[D.LABEL_COL].tolist()[4] == 1
    assert out6[D.LABEL_COL].iloc[-1] == 1  # persists

    out12 = D.apply_label_horizon(df, prediction_horizon_hours=12, positive_persists=True)
    # 10-12 = -2 -> clipped at hour 0, so every hour is positive.
    assert out12[D.LABEL_COL].sum() == 15


def test_non_septic_patient_all_negative():
    df = pd.DataFrame({D.ID_COL: 1, D.HOUR_COL: range(8), D.ONSET_COL: np.nan})
    out = D.apply_label_horizon(df, prediction_horizon_hours=6)
    assert out[D.LABEL_COL].sum() == 0


# --------------------------------------------------------------------------- #
# Optional model smoke test (skipped if libraries are absent)                  #
# --------------------------------------------------------------------------- #
def test_model_training_smoke(feature_bundle):
    pytest.importorskip("sklearn")
    xgboost = pytest.importorskip("xgboost")  # noqa: F841

    X, y, groups, names = feature_bundle
    cfg = Config()
    cfg = cfg.with_overrides(
        model={"which": ["xgboost"], "xgboost": {"n_estimators": 30, "max_depth": 3}},
        cv={"n_splits": 3, "stratified": True},
    )
    cv = T.run_cross_validation(X, y, groups, names, cfg)
    oof = cv.oof_predictions["xgboost"]
    assert oof.shape[0] == len(y)
    assert np.isfinite(oof).all()          # every row scored
    assert ((oof >= 0) & (oof <= 1)).all()  # valid probabilities
