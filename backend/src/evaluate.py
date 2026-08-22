"""Evaluation, explainability and artifact persistence.

Provides:

- Threshold-independent metrics: **AUROC** and **AUPRC** (average precision),
  the two headline numbers for a highly imbalanced early-warning task.
- A **sensitivity / specificity / PPV** table across decision thresholds so a
  clinically appropriate operating point can be chosen.
- **SHAP** (TreeExplainer) global feature importances and a summary plot for
  clinical explainability.
- Persistence of the best model (``joblib``), metric summaries (JSON/CSV) and
  out-of-fold predictions.

AUROC/AUPRC prefer scikit-learn's implementations and fall back to equivalent
NumPy implementations when scikit-learn is unavailable, so evaluation can run in
minimal environments. SHAP and joblib are imported lazily.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .train import CVResult

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Threshold-independent metrics (sklearn-preferred, NumPy fallback)            #
# --------------------------------------------------------------------------- #
def _auroc_numpy(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact AUROC via the rank (Mann-Whitney U) statistic, with tie handling."""
    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # Average ranks (1-based) with ties resolved to their mean rank.
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty(len(y_score), dtype=float)
    sorted_scores = y_score[order]
    i = 0
    n = len(y_score)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = ranks[pos].sum()
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _average_precision_numpy(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Average precision (AUPRC) using the step-wise definition sklearn uses."""
    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - recall_prev) * precision))


def binary_auroc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """AUROC, preferring scikit-learn and falling back to NumPy."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    try:
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(y_true, y_score))
    except ImportError:
        return _auroc_numpy(y_true, y_score)


def binary_auprc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """AUPRC / average precision, preferring scikit-learn, NumPy fallback."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    try:
        from sklearn.metrics import average_precision_score

        return float(average_precision_score(y_true, y_score))
    except ImportError:
        return _average_precision_numpy(y_true, y_score)


# --------------------------------------------------------------------------- #
# Threshold-dependent metrics                                                  #
# --------------------------------------------------------------------------- #
def threshold_metrics(
    y_true: Sequence[int],
    y_score: Sequence[float],
    thresholds: Sequence[float],
) -> pd.DataFrame:
    """Confusion-based metrics at each decision threshold.

    Columns: threshold, tp, fp, tn, fn, sensitivity (recall/TPR),
    specificity (TNR), precision (PPV), npv, f1, accuracy, alarm_rate.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    p = int((y_true == 1).sum())
    n = int((y_true == 0).sum())

    rows: List[Dict[str, float]] = []
    for thr in thresholds:
        pred = (y_score >= thr).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        tn = int(((pred == 0) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        sensitivity = tp / p if p else float("nan")
        specificity = tn / n if n else float("nan")
        precision = tp / (tp + fp) if (tp + fp) else float("nan")
        npv = tn / (tn + fn) if (tn + fn) else float("nan")
        f1 = (
            2 * precision * sensitivity / (precision + sensitivity)
            if precision and sensitivity and not np.isnan(precision)
            else 0.0
        )
        accuracy = (tp + tn) / (p + n) if (p + n) else float("nan")
        alarm_rate = (tp + fp) / (p + n) if (p + n) else float("nan")
        rows.append(
            dict(
                threshold=round(float(thr), 4), tp=tp, fp=fp, tn=tn, fn=fn,
                sensitivity=round(sensitivity, 4), specificity=round(specificity, 4),
                precision=round(precision, 4) if not np.isnan(precision) else float("nan"),
                npv=round(npv, 4), f1=round(f1, 4), accuracy=round(accuracy, 4),
                alarm_rate=round(alarm_rate, 4),
            )
        )
    return pd.DataFrame(rows)


def summarize_predictions(
    y_true: Sequence[int],
    y_score: Sequence[float],
    thresholds: Sequence[float],
) -> Dict[str, Any]:
    """Bundle AUROC, AUPRC, prevalence and the threshold table for one model."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)

    table = threshold_metrics(y_true, y_score, thresholds)
    best_row = table.loc[table["f1"].idxmax()] if not table.empty else None

    return {
        "n_samples": int(len(y_true)),
        "n_positive": int((y_true == 1).sum()),
        "prevalence": round(float((y_true == 1).mean()), 4),
        "auroc": round(binary_auroc(y_true, y_score), 4),
        "auprc": round(binary_auprc(y_true, y_score), 4),
        "best_f1_threshold": None if best_row is None else float(best_row["threshold"]),
        "best_f1": None if best_row is None else float(best_row["f1"]),
        "threshold_table": table.to_dict(orient="records"),
    }


# --------------------------------------------------------------------------- #
# Cross-validation evaluation                                                  #
# --------------------------------------------------------------------------- #
def evaluate_cv(cv: CVResult, thresholds: Sequence[float]) -> Dict[str, Any]:
    """Evaluate every model's out-of-fold predictions; select best by AUPRC.

    AUPRC is the primary selection metric because it is far more informative
    than AUROC under the extreme class imbalance of sepsis onset.
    """
    per_model: Dict[str, Any] = {}
    for model_name, oof in cv.oof_predictions.items():
        mask = ~np.isnan(oof)
        if mask.sum() == 0:
            logger.warning("No OOF predictions for %s; skipping.", model_name)
            continue
        summary = summarize_predictions(cv.y_true[mask], oof[mask], thresholds)
        per_model[model_name] = summary
        logger.info("[%s] OOF AUROC=%.4f AUPRC=%.4f (prevalence=%.3f)",
                    model_name, summary["auroc"], summary["auprc"],
                    summary["prevalence"])

    if not per_model:
        raise RuntimeError("No models produced evaluable OOF predictions.")

    best_model = max(per_model, key=lambda m: per_model[m]["auprc"])
    logger.info("Best model by OOF AUPRC: %s (AUPRC=%.4f)",
                best_model, per_model[best_model]["auprc"])

    return {"best_model": best_model, "models": per_model}


# --------------------------------------------------------------------------- #
# SHAP explainability                                                          #
# --------------------------------------------------------------------------- #
def compute_shap_global(
    model: Any,
    X: pd.DataFrame,
    feature_names: List[str],
    top_k: int = 20,
    sample_size: int = 2000,
    summary_plot_path: Optional[str | Path] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute global SHAP importances and (optionally) save a summary plot.

    Uses ``shap.TreeExplainer``. Returns a DataFrame of
    ``feature, mean_abs_shap`` sorted descending, limited to ``top_k`` rows.
    Gracefully degrades if plotting fails.
    """
    try:
        import shap
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "shap is required for explainability. Install with `pip install shap`."
        ) from exc

    # Sub-sample rows for tractable SHAP computation.
    if len(X) > sample_size:
        X_sample = X.sample(n=sample_size, random_state=seed)
    else:
        X_sample = X

    logger.info("Computing SHAP values on %d rows...", len(X_sample))
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # Binary classifiers may return a list [class0, class1]; take positive class.
    if isinstance(shap_values, list):
        shap_arr = np.asarray(shap_values[-1])
    else:
        shap_arr = np.asarray(shap_values)
    if shap_arr.ndim == 3:  # (n, features, classes)
        shap_arr = shap_arr[:, :, -1]

    mean_abs = np.abs(shap_arr).mean(axis=0)
    importance = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    if summary_plot_path is not None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            plt.figure()
            shap.summary_plot(shap_arr, X_sample, show=False, max_display=top_k)
            plt.tight_layout()
            out = Path(summary_plot_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(out, dpi=120, bbox_inches="tight")
            plt.close("all")
            logger.info("Saved SHAP summary plot to %s", out)
        except Exception as exc:  # noqa: BLE001 - plotting must never crash a run
            logger.warning("Failed to render SHAP summary plot: %s", exc)

    return importance.head(top_k)


# --------------------------------------------------------------------------- #
# Persistence                                                                  #
# --------------------------------------------------------------------------- #
def save_model(model: Any, path: str | Path, metadata: Optional[Dict[str, Any]] = None) -> Path:
    """Persist a fitted model (and optional metadata) with joblib."""
    try:
        import joblib
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("joblib is required to save models.") from exc

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model, "metadata": metadata or {}}
    joblib.dump(payload, out)
    logger.info("Saved model artifact to %s", out)
    return out


def save_metrics(summary: Dict[str, Any], artifacts_dir: str | Path) -> Path:
    """Write the metric summary to JSON and per-model threshold tables to CSV."""
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "metrics_summary.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    logger.info("Wrote metric summary to %s", json_path)

    for model_name, model_summary in summary.get("models", {}).items():
        table = pd.DataFrame(model_summary["threshold_table"])
        csv_path = out_dir / f"threshold_metrics_{model_name}.csv"
        table.to_csv(csv_path, index=False)
        logger.info("Wrote threshold table to %s", csv_path)

    return json_path


def save_oof_predictions(cv: CVResult, artifacts_dir: str | Path) -> Path:
    """Write out-of-fold predictions (per model) with patient_id and label."""
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data: Dict[str, Any] = {"patient_id": cv.groups, "SepsisLabel": cv.y_true}
    for model_name, oof in cv.oof_predictions.items():
        data[f"oof_{model_name}"] = oof
    df = pd.DataFrame(data)
    out_path = out_dir / "oof_predictions.csv"
    df.to_csv(out_path, index=False)
    logger.info("Wrote OOF predictions to %s", out_path)
    return out_path


def save_feature_importance(importance: pd.DataFrame, artifacts_dir: str | Path) -> Path:
    """Persist the SHAP global importance table to CSV."""
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "shap_feature_importance.csv"
    importance.to_csv(out_path, index=False)
    logger.info("Wrote SHAP importances to %s", out_path)
    return out_path
