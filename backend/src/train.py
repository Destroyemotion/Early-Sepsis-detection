"""Model training with strictly patient-level grouped cross-validation.

Design choices
--------------
- **No patient leakage.** Folds are generated with scikit-learn's
  :class:`StratifiedGroupKFold` (or :class:`GroupKFold`), grouping on
  ``patient_id`` so a patient's rows never span train and validation. A
  dependency-free reference splitter is provided as a fallback purely so the
  invariant remains testable in minimal environments.
- **Native missing-value handling.** XGBoost uses ``tree_method="hist"`` and
  LightGBM consumes NaNs directly; features are passed through un-imputed.
- **Class imbalance.** ``scale_pos_weight`` is recomputed *per training fold*
  as ``n_negative / n_positive`` so no validation information leaks into the
  weighting.

The heavy learners (xgboost / lightgbm) are imported lazily inside factory
functions so this module -- and the data/feature/split logic it contains -- can
be imported and unit-tested without them installed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import Config
from .data import ID_COL, LABEL_COL

logger = logging.getLogger(__name__)

FoldIndices = Tuple[np.ndarray, np.ndarray]


# --------------------------------------------------------------------------- #
# Class imbalance                                                              #
# --------------------------------------------------------------------------- #
def compute_scale_pos_weight(y: Sequence[int]) -> float:
    """Return ``n_negative / n_positive`` for imbalance correction.

    Falls back to ``1.0`` when there are no positives (degenerate fold), which
    keeps training numerically well-behaved.
    """
    y_arr = np.asarray(y)
    n_pos = int((y_arr == 1).sum())
    n_neg = int((y_arr == 0).sum())
    if n_pos == 0:
        logger.warning("No positive samples present; scale_pos_weight defaults to 1.0.")
        return 1.0
    return float(n_neg) / float(n_pos)


# --------------------------------------------------------------------------- #
# Patient-level fold generation                                                #
# --------------------------------------------------------------------------- #
def _sklearn_group_folds(
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    stratified: bool,
    seed: int,
) -> List[FoldIndices]:
    """Generate folds using scikit-learn's grouped splitters (primary path)."""
    if stratified:
        from sklearn.model_selection import StratifiedGroupKFold

        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
        )
        return [(tr, va) for tr, va in splitter.split(np.zeros(len(y)), y, groups)]

    from sklearn.model_selection import GroupKFold

    splitter = GroupKFold(n_splits=n_splits)
    return [(tr, va) for tr, va in splitter.split(np.zeros(len(y)), y, groups)]


def _fallback_group_folds(
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    seed: int,
) -> List[FoldIndices]:
    """Dependency-free grouped splitter used only when scikit-learn is absent.

    Assigns whole groups to folds (so no group is split), spreading positive
    groups across folds for light stratification. Not a substitute for
    scikit-learn in production -- it exists so the no-leakage invariant can be
    verified in minimal test environments.
    """
    rng = np.random.default_rng(seed)
    unique_groups = np.array(sorted(pd.unique(groups)))

    # Per-group positive indicator, to balance folds by outcome.
    pos_by_group = (
        pd.DataFrame({"g": groups, "y": y}).groupby("g")["y"].max()
    )
    order_pos = rng.permutation(
        [g for g in unique_groups if pos_by_group.get(g, 0) == 1]
    )
    order_neg = rng.permutation(
        [g for g in unique_groups if pos_by_group.get(g, 0) == 0]
    )

    fold_of: Dict[Any, int] = {}
    for i, g in enumerate(order_pos):
        fold_of[g] = i % n_splits
    for i, g in enumerate(order_neg):
        fold_of[g] = i % n_splits

    group_fold = np.array([fold_of[g] for g in groups])
    folds: List[FoldIndices] = []
    all_idx = np.arange(len(y))
    for k in range(n_splits):
        val_mask = group_fold == k
        folds.append((all_idx[~val_mask], all_idx[val_mask]))
    return folds


def make_cv_folds(
    y: Sequence[int],
    groups: Sequence[Any],
    n_splits: int,
    stratified: bool = True,
    seed: int = 42,
) -> List[FoldIndices]:
    """Materialise patient-level CV folds as (train_idx, val_idx) pairs.

    Uses scikit-learn when importable, otherwise a dependency-free fallback.
    Either way, the guarantee holds: **no group_id appears in both the train
    and validation index of any fold.**
    """
    y_arr = np.asarray(y)
    groups_arr = np.asarray(groups)
    if len(y_arr) != len(groups_arr):
        raise ValueError("y and groups must have equal length.")

    n_groups = len(pd.unique(groups_arr))
    if n_splits > n_groups:
        raise ValueError(
            f"n_splits={n_splits} exceeds number of patients ({n_groups})."
        )

    try:
        folds = _sklearn_group_folds(y_arr, groups_arr, n_splits, stratified, seed)
        logger.info("Generated %d patient-level folds via scikit-learn "
                    "(%s).", n_splits,
                    "StratifiedGroupKFold" if stratified else "GroupKFold")
    except ImportError:
        folds = _fallback_group_folds(y_arr, groups_arr, n_splits, seed)
        logger.warning("scikit-learn not available; used dependency-free "
                       "grouped splitter fallback.")
    return folds


# --------------------------------------------------------------------------- #
# Model factories (lazy heavy imports)                                         #
# --------------------------------------------------------------------------- #
def build_xgboost(params: Dict[str, Any], scale_pos_weight: float, seed: int):
    """Construct an XGBoost classifier with native NaN handling."""
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "xgboost is required to train the XGBoost model. "
            "Install it with `pip install xgboost`."
        ) from exc

    kwargs: Dict[str, Any] = dict(
        tree_method="hist",         # native missing-value handling
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        n_jobs=-1,
        random_state=seed,
    )
    kwargs.update(params)
    return XGBClassifier(**kwargs)


def build_lightgbm(params: Dict[str, Any], scale_pos_weight: float, seed: int):
    """Construct a LightGBM classifier with native NaN handling."""
    try:
        from lightgbm import LGBMClassifier
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "lightgbm is required to train the LightGBM model. "
            "Install it with `pip install lightgbm`."
        ) from exc

    kwargs: Dict[str, Any] = dict(
        objective="binary",
        scale_pos_weight=scale_pos_weight,
        subsample_freq=1,           # required for `subsample` to take effect
        n_jobs=-1,
        random_state=seed,
        verbosity=-1,
    )
    kwargs.update(params)
    return LGBMClassifier(**kwargs)


_MODEL_BUILDERS: Dict[str, Callable[..., Any]] = {
    "xgboost": build_xgboost,
    "lightgbm": build_lightgbm,
}


# --------------------------------------------------------------------------- #
# Results container                                                            #
# --------------------------------------------------------------------------- #
@dataclass
class CVResult:
    """Cross-validation outputs for one or more models."""

    feature_names: List[str]
    y_true: np.ndarray
    groups: np.ndarray
    fold_indices: List[FoldIndices]
    oof_predictions: Dict[str, np.ndarray] = field(default_factory=dict)
    fold_models: Dict[str, List[Any]] = field(default_factory=dict)
    fold_scale_pos_weight: Dict[str, List[float]] = field(default_factory=dict)

    def model_names(self) -> List[str]:
        return list(self.oof_predictions.keys())


# --------------------------------------------------------------------------- #
# Training loops                                                               #
# --------------------------------------------------------------------------- #
def _train_single_model(
    model_name: str,
    X: pd.DataFrame,
    y: np.ndarray,
    folds: List[FoldIndices],
    params: Dict[str, Any],
    seed: int,
) -> Tuple[np.ndarray, List[Any], List[float]]:
    """Train one model across all folds; return OOF preds, models, weights."""
    if model_name not in _MODEL_BUILDERS:
        raise ValueError(f"Unknown model {model_name!r}.")

    builder = _MODEL_BUILDERS[model_name]
    oof = np.full(len(y), np.nan, dtype=float)
    models: List[Any] = []
    weights: List[float] = []

    for fold_i, (train_idx, val_idx) in enumerate(folds):
        X_tr, y_tr = X.iloc[train_idx], y[train_idx]
        X_va = X.iloc[val_idx]

        spw = compute_scale_pos_weight(y_tr)
        weights.append(spw)

        model = builder(params, spw, seed)
        model.fit(X_tr, y_tr)
        oof[val_idx] = model.predict_proba(X_va)[:, 1]
        models.append(model)

        logger.info(
            "[%s] fold %d/%d: train=%d val=%d scale_pos_weight=%.2f",
            model_name, fold_i + 1, len(folds), len(train_idx), len(val_idx), spw,
        )

    if np.isnan(oof).any():
        # Every row should be a validation row exactly once across folds.
        logger.warning("[%s] %d rows never received an OOF prediction.",
                        model_name, int(np.isnan(oof).sum()))
    return oof, models, weights


def run_cross_validation(
    X: pd.DataFrame,
    y: Sequence[int],
    groups: Sequence[Any],
    feature_names: List[str],
    cfg: Config,
) -> CVResult:
    """Run patient-level grouped CV for every model in ``cfg.model.which``."""
    y_arr = np.asarray(y).astype(int)
    groups_arr = np.asarray(groups)

    folds = make_cv_folds(
        y_arr, groups_arr,
        n_splits=cfg.cv.n_splits,
        stratified=cfg.cv.stratified,
        seed=cfg.seed,
    )

    result = CVResult(
        feature_names=feature_names,
        y_true=y_arr,
        groups=groups_arr,
        fold_indices=folds,
    )

    params_by_model = {"xgboost": cfg.model.xgboost, "lightgbm": cfg.model.lightgbm}
    for model_name in cfg.model.which:
        logger.info("=== Training %s across %d folds ===", model_name, len(folds))
        oof, models, weights = _train_single_model(
            model_name, X, y_arr, folds, params_by_model[model_name], cfg.seed
        )
        result.oof_predictions[model_name] = oof
        result.fold_models[model_name] = models
        result.fold_scale_pos_weight[model_name] = weights

    return result


def fit_full_model(
    model_name: str,
    X: pd.DataFrame,
    y: Sequence[int],
    cfg: Config,
):
    """Refit a model on the entire dataset (for the deployable artifact)."""
    y_arr = np.asarray(y).astype(int)
    params = {"xgboost": cfg.model.xgboost, "lightgbm": cfg.model.lightgbm}[model_name]
    spw = compute_scale_pos_weight(y_arr)
    logger.info("Refitting %s on full data (n=%d, scale_pos_weight=%.2f).",
                model_name, len(y_arr), spw)
    model = _MODEL_BUILDERS[model_name](params, spw, cfg.seed)
    model.fit(X, y_arr)
    return model
