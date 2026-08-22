#!/usr/bin/env python3
"""Command-line entry point for the early-stage sepsis detection pipeline.

Subcommands
-----------
``generate``
    Create a synthetic hourly ICU dataset and write it to CSV.

``train``
    Load data (synthetic generator, a CSV, or a PhysioNet ``.psv`` directory),
    engineer leakage-safe features, run patient-level grouped cross-validation
    with XGBoost and LightGBM, evaluate (AUROC / AUPRC / threshold table),
    compute SHAP explanations, and persist all artifacts.

``demo``
    Convenience: ``generate`` then ``train`` end-to-end, out of the box.

Examples
--------
    python main.py demo
    python main.py generate --n-patients 5000 --out data/synthetic.csv
    python main.py train --data data/synthetic.csv --horizon 12
    python main.py train --data /path/to/training_setA --models xgboost
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd

from src import data as data_mod
from src import evaluate as eval_mod
from src import features as feat_mod
from src import train as train_mod
from src.config import Config, load_config

logger = logging.getLogger("sepsis")


# --------------------------------------------------------------------------- #
# Logging                                                                      #
# --------------------------------------------------------------------------- #
def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


# --------------------------------------------------------------------------- #
# Config assembly from CLI                                                     #
# --------------------------------------------------------------------------- #
def _build_config(args: argparse.Namespace) -> Config:
    """Load YAML config and overlay any CLI overrides."""
    cfg = load_config(getattr(args, "config", None))

    if getattr(args, "seed", None) is not None:
        # `seed` is a top-level scalar, so update it via dataclasses.replace.
        from dataclasses import replace
        cfg = replace(cfg, seed=args.seed)

    if getattr(args, "horizon", None) is not None:
        cfg = cfg.with_overrides(
            labeling={"prediction_horizon_hours": args.horizon}
        )
    if getattr(args, "n_patients", None) is not None:
        cfg = cfg.with_overrides(data={"n_patients": args.n_patients})
    if getattr(args, "models", None):
        cfg = cfg.with_overrides(model={"which": args.models})
    if getattr(args, "artifacts_dir", None) is not None:
        cfg = cfg.with_overrides(output={"artifacts_dir": args.artifacts_dir})
    return cfg


# --------------------------------------------------------------------------- #
# Data acquisition                                                             #
# --------------------------------------------------------------------------- #
def _load_frame(cfg: Config, data_arg: Optional[str]) -> pd.DataFrame:
    """Resolve ``--data`` into a canonical hourly frame.

    - directory  -> PhysioNet ``.psv`` loader
    - ``*.csv``  -> previously saved dataset (re-horizoned if it carries onset)
    - ``None``   -> generate a fresh synthetic dataset from config
    """
    if data_arg is None:
        logger.info("No --data provided; generating synthetic dataset.")
        return data_mod.generate_synthetic_dataset(
            n_patients=cfg.data.n_patients,
            sepsis_prevalence=cfg.data.sepsis_prevalence,
            min_hours=cfg.data.min_hours,
            max_hours=cfg.data.max_hours,
            missing_vital_rate=cfg.data.missing_vital_rate,
            lab_measure_every=cfg.data.lab_measure_every,
            prediction_horizon_hours=cfg.labeling.prediction_horizon_hours,
            positive_persists=cfg.labeling.positive_persists,
            seed=cfg.seed,
        )

    path = Path(data_arg)
    if path.is_dir():
        df = data_mod.load_physionet(path)
        logger.info("Loaded PhysioNet data; using its native SepsisLabel.")
        return df

    df = data_mod.read_dataset(path)
    # If the CSV carries ground-truth onset (synthetic), honour the configured
    # horizon so --horizon works on saved synthetic data too.
    if data_mod.ONSET_COL in df.columns:
        df = data_mod.apply_label_horizon(
            df,
            prediction_horizon_hours=cfg.labeling.prediction_horizon_hours,
            positive_persists=cfg.labeling.positive_persists,
        )
    return df


# --------------------------------------------------------------------------- #
# Subcommand: generate                                                         #
# --------------------------------------------------------------------------- #
def cmd_generate(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    df = data_mod.generate_synthetic_dataset(
        n_patients=cfg.data.n_patients,
        sepsis_prevalence=cfg.data.sepsis_prevalence,
        min_hours=cfg.data.min_hours,
        max_hours=cfg.data.max_hours,
        missing_vital_rate=cfg.data.missing_vital_rate,
        lab_measure_every=cfg.data.lab_measure_every,
        prediction_horizon_hours=cfg.labeling.prediction_horizon_hours,
        positive_persists=cfg.labeling.positive_persists,
        seed=cfg.seed,
    )
    out = args.out or cfg.data.output_path
    data_mod.save_dataset(df, out)
    print(f"\nGenerated {len(df):,} patient-hours "
          f"({df[data_mod.ID_COL].nunique():,} patients, "
          f"{df[data_mod.LABEL_COL].mean() * 100:.2f}% positive) -> {out}")
    return 0


# --------------------------------------------------------------------------- #
# Subcommand: train                                                            #
# --------------------------------------------------------------------------- #
def cmd_train(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    artifacts_dir = Path(cfg.output.artifacts_dir)

    # 1) Data + features -------------------------------------------------- #
    df = _load_frame(cfg, args.data)
    X, y, groups, feature_names = feat_mod.build_feature_matrix(df, cfg.features)

    # 2) Cross-validation ------------------------------------------------- #
    try:
        cv = train_mod.run_cross_validation(X, y, groups, feature_names, cfg)
    except ImportError as exc:
        logger.error("Cannot train: %s", exc)
        print("\nERROR: model libraries missing. "
              "Run `pip install -r requirements.txt` first.", file=sys.stderr)
        return 2

    # 3) Evaluate --------------------------------------------------------- #
    summary = eval_mod.evaluate_cv(cv, cfg.evaluation.thresholds)
    summary["config"] = {
        "prediction_horizon_hours": cfg.labeling.prediction_horizon_hours,
        "n_splits": cfg.cv.n_splits,
        "stratified": cfg.cv.stratified,
        "n_features": len(feature_names),
        "models": cfg.model.which,
    }
    eval_mod.save_metrics(summary, artifacts_dir)
    eval_mod.save_oof_predictions(cv, artifacts_dir)

    # 4) Refit best model on all data + persist --------------------------- #
    best_model_name = summary["best_model"]
    best_model = train_mod.fit_full_model(best_model_name, X, y, cfg)
    eval_mod.save_model(
        best_model,
        artifacts_dir / f"best_model_{best_model_name}.joblib",
        metadata={
            "model_name": best_model_name,
            "feature_names": feature_names,
            "prediction_horizon_hours": cfg.labeling.prediction_horizon_hours,
            "oof_auroc": summary["models"][best_model_name]["auroc"],
            "oof_auprc": summary["models"][best_model_name]["auprc"],
        },
    )

    # 5) SHAP explainability ---------------------------------------------- #
    try:
        importance = eval_mod.compute_shap_global(
            best_model, X, feature_names,
            top_k=cfg.evaluation.top_k_features,
            sample_size=cfg.evaluation.shap_sample_size,
            summary_plot_path=artifacts_dir / "shap_summary.png",
            seed=cfg.seed,
        )
        eval_mod.save_feature_importance(importance, artifacts_dir)
    except ImportError as exc:
        logger.warning("Skipping SHAP explainability: %s", exc)
        importance = None

    _print_report(summary, importance, artifacts_dir)
    return 0


# --------------------------------------------------------------------------- #
# Subcommand: demo                                                             #
# --------------------------------------------------------------------------- #
def cmd_demo(args: argparse.Namespace) -> int:
    logger.info("Running end-to-end demo (generate -> train -> evaluate).")
    args.data = None  # force fresh synthetic generation
    return cmd_train(args)


# --------------------------------------------------------------------------- #
# Reporting                                                                    #
# --------------------------------------------------------------------------- #
def _print_report(summary: dict, importance, artifacts_dir: Path) -> None:
    print("\n" + "=" * 68)
    print(" EARLY-STAGE SEPSIS DETECTION — OUT-OF-FOLD RESULTS")
    print("=" * 68)
    cfg_info = summary.get("config", {})
    print(f" Prediction horizon : {cfg_info.get('prediction_horizon_hours', '?')} h "
          f"| folds: {cfg_info.get('n_splits', '?')} "
          f"| features: {cfg_info.get('n_features', '?')}")
    print("-" * 68)
    print(f" {'Model':<12}{'AUROC':>10}{'AUPRC':>10}{'Best-F1':>10}{'@thr':>8}")
    print("-" * 68)
    for name, m in summary["models"].items():
        marker = "*" if name == summary["best_model"] else " "
        print(f"{marker}{name:<12}{m['auroc']:>10.4f}{m['auprc']:>10.4f}"
              f"{(m['best_f1'] or 0):>10.4f}{(m['best_f1_threshold'] or 0):>8.2f}")
    print("-" * 68)
    print(f" Best model (by AUPRC): {summary['best_model']}   (* )")
    if importance is not None and len(importance):
        print("\n Top SHAP features:")
        for _, row in importance.head(10).iterrows():
            print(f"   {row['feature']:<28} {row['mean_abs_shap']:.4f}")
    print(f"\n Artifacts written to: {artifacts_dir}/")
    print("=" * 68 + "\n")


# --------------------------------------------------------------------------- #
# Argument parsing                                                             #
# --------------------------------------------------------------------------- #
def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None, help="Path to YAML config.")
    p.add_argument("--seed", type=int, default=None, help="Random seed override.")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Early-stage sepsis detection pipeline (PhysioNet-2019 style).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # generate
    g = sub.add_parser("generate", help="Generate a synthetic dataset.")
    _add_common(g)
    g.add_argument("--n-patients", type=int, default=None)
    g.add_argument("--out", default=None, help="Output CSV path.")
    g.set_defaults(func=cmd_generate)

    # train
    t = sub.add_parser("train", help="Run grouped CV training + evaluation.")
    _add_common(t)
    t.add_argument("--data", default=None,
                   help="CSV file or PhysioNet .psv directory. "
                        "If omitted, synthetic data is generated.")
    t.add_argument("--horizon", type=int, default=None,
                   help="Prediction-horizon lead time in hours (default 6).")
    t.add_argument("--models", nargs="+", default=None,
                   choices=["xgboost", "lightgbm"])
    t.add_argument("--n-patients", type=int, default=None)
    t.add_argument("--artifacts-dir", default=None)
    t.set_defaults(func=cmd_train)

    # demo
    d = sub.add_parser("demo", help="End-to-end demo on synthetic data.")
    _add_common(d)
    d.add_argument("--horizon", type=int, default=None)
    d.add_argument("--models", nargs="+", default=None,
                   choices=["xgboost", "lightgbm"])
    d.add_argument("--n-patients", type=int, default=None)
    d.add_argument("--artifacts-dir", default=None)
    d.set_defaults(func=cmd_demo)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.log_level)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
