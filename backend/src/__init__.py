"""Early-stage sepsis detection pipeline.

A modular, leakage-safe machine-learning pipeline for hourly ICU patient
time-series, inspired by the PhysioNet 2019 Sepsis Challenge format.

Modules
-------
- :mod:`src.config`   -- typed configuration loaded from YAML.
- :mod:`src.data`     -- synthetic data generator + PhysioNet .psv loader.
- :mod:`src.features` -- leakage-safe feature engineering.
- :mod:`src.train`    -- patient-level grouped CV training (XGBoost / LightGBM).
- :mod:`src.evaluate` -- metrics, SHAP explainability, artifact persistence.
"""

from __future__ import annotations

__version__ = "1.0.0"

__all__ = ["config", "data", "features", "train", "evaluate"]
