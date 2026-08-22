"""Typed configuration for the sepsis detection pipeline.

Configuration is expressed as a tree of frozen dataclasses so that every
consumer gets attribute access, IDE autocompletion and validation, rather than
passing raw dictionaries around. Load the shipped defaults with
:func:`load_config` (optionally overlaying a user YAML), e.g.::

    from src.config import load_config
    cfg = load_config("configs/default.yaml")
    print(cfg.labeling.prediction_horizon_hours)  # -> 6
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import yaml

logger = logging.getLogger(__name__)

# Path to the defaults shipped with the repository.
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


# --------------------------------------------------------------------------- #
# Sub-configs                                                                  #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DataConfig:
    """Synthetic-data generation parameters."""

    n_patients: int = 2000
    sepsis_prevalence: float = 0.08
    min_hours: int = 8
    max_hours: int = 72
    missing_vital_rate: float = 0.05
    lab_measure_every: int = 8
    output_path: str = "data/synthetic.csv"

    def __post_init__(self) -> None:
        if not 0.0 < self.sepsis_prevalence < 1.0:
            raise ValueError("sepsis_prevalence must be in (0, 1).")
        if self.min_hours < 2:
            raise ValueError("min_hours must be >= 2 to build any history.")
        if self.max_hours < self.min_hours:
            raise ValueError("max_hours must be >= min_hours.")


@dataclass(frozen=True)
class LabelingConfig:
    """Label-horizon parameters (the 'early warning' lead time)."""

    prediction_horizon_hours: int = 6
    positive_persists: bool = True

    def __post_init__(self) -> None:
        if self.prediction_horizon_hours < 0:
            raise ValueError("prediction_horizon_hours must be >= 0.")


@dataclass(frozen=True)
class FeaturesConfig:
    """Feature-engineering parameters."""

    ffill_cutoff_hours: int = 24
    rolling_windows: List[int] = field(default_factory=lambda: [3, 6, 12])
    rolling_aggs: List[str] = field(
        default_factory=lambda: ["mean", "min", "max", "std", "delta", "slope"]
    )
    lab_columns: List[str] = field(
        default_factory=lambda: [
            "Lactate", "WBC", "Creatinine", "Platelets", "Bilirubin_total",
            "BUN", "Glucose", "Potassium", "Hct", "Hgb",
        ]
    )
    vital_columns: List[str] = field(
        default_factory=lambda: ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
    )
    dynamic_columns: List[str] = field(
        default_factory=lambda: [
            "HR", "O2Sat", "Temp", "SBP", "DBP", "Resp", "MAP",
            "ShockIndex", "PulsePressure", "Lactate", "WBC", "Creatinine",
        ]
    )
    demographic_columns: List[str] = field(
        default_factory=lambda: ["Age", "Gender", "ICULOS", "HospAdmTime"]
    )

    _VALID_AGGS = frozenset({"mean", "min", "max", "std", "delta", "slope"})

    def __post_init__(self) -> None:
        if self.ffill_cutoff_hours < 0:
            raise ValueError("ffill_cutoff_hours must be >= 0.")
        if any(w < 2 for w in self.rolling_windows):
            raise ValueError("rolling_windows entries must be >= 2.")
        bad = set(self.rolling_aggs) - self._VALID_AGGS
        if bad:
            raise ValueError(f"Unknown rolling_aggs: {sorted(bad)}")


@dataclass(frozen=True)
class CVConfig:
    """Cross-validation parameters. Splits are always at patient_id level."""

    n_splits: int = 5
    stratified: bool = True

    def __post_init__(self) -> None:
        if self.n_splits < 2:
            raise ValueError("n_splits must be >= 2.")


@dataclass(frozen=True)
class ModelConfig:
    """Model selection and per-learner hyperparameters."""

    which: List[str] = field(default_factory=lambda: ["xgboost", "lightgbm"])
    xgboost: Dict[str, Any] = field(default_factory=dict)
    lightgbm: Dict[str, Any] = field(default_factory=dict)

    _VALID_MODELS = frozenset({"xgboost", "lightgbm"})

    def __post_init__(self) -> None:
        bad = set(self.which) - self._VALID_MODELS
        if bad:
            raise ValueError(f"Unknown model(s): {sorted(bad)}")
        if not self.which:
            raise ValueError("At least one model must be selected.")


@dataclass(frozen=True)
class EvaluationConfig:
    """Metric-threshold and SHAP parameters."""

    thresholds: List[float] = field(
        default_factory=lambda: [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    )
    shap_sample_size: int = 2000
    top_k_features: int = 20


@dataclass(frozen=True)
class OutputConfig:
    """Artifact output locations."""

    artifacts_dir: str = "artifacts"


# --------------------------------------------------------------------------- #
# Root config                                                                  #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Config:
    """Root configuration object for the whole pipeline."""

    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    labeling: LabelingConfig = field(default_factory=LabelingConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    cv: CVConfig = field(default_factory=CVConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    # -- construction helpers ------------------------------------------------ #
    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Config":
        """Build a :class:`Config` from a (possibly partial) mapping.

        Unknown top-level keys raise, to catch typos in user YAML early.
        """
        known = {
            "seed", "data", "labeling", "features", "cv",
            "model", "evaluation", "output",
        }
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown config section(s): {sorted(unknown)}")

        return cls(
            seed=int(raw.get("seed", 42)),
            data=DataConfig(**raw.get("data", {})),
            labeling=LabelingConfig(**raw.get("labeling", {})),
            features=FeaturesConfig(**raw.get("features", {})),
            cv=CVConfig(**raw.get("cv", {})),
            model=ModelConfig(**raw.get("model", {})),
            evaluation=EvaluationConfig(**raw.get("evaluation", {})),
            output=OutputConfig(**raw.get("output", {})),
        )

    def with_overrides(self, **section_overrides: Mapping[str, Any]) -> "Config":
        """Return a new Config with shallow per-section overrides applied.

        Example::

            cfg = cfg.with_overrides(labeling={"prediction_horizon_hours": 12})
        """
        updates: Dict[str, Any] = {}
        for section, values in section_overrides.items():
            if not hasattr(self, section):
                raise ValueError(f"Unknown config section: {section!r}")
            current = getattr(self, section)
            if hasattr(current, "__dataclass_fields__"):
                updates[section] = replace(current, **values)  # type: ignore[arg-type]
            else:
                updates[section] = values
        return replace(self, **updates)


def load_config(path: Optional[str | Path] = None) -> Config:
    """Load configuration from YAML, falling back to shipped defaults.

    Parameters
    ----------
    path:
        Path to a YAML file. If ``None``, the packaged ``configs/default.yaml``
        is used.

    Raises
    ------
    FileNotFoundError
        If an explicit ``path`` is provided but does not exist.
    ValueError
        If the YAML is malformed or contains unknown keys/invalid values.
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    logger.info("Loading configuration from %s", cfg_path)
    try:
        with cfg_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    except yaml.YAMLError as exc:  # pragma: no cover - passthrough of parse error
        raise ValueError(f"Failed to parse YAML config {cfg_path}: {exc}") from exc

    if not isinstance(raw, Mapping):
        raise ValueError(f"Top-level YAML in {cfg_path} must be a mapping.")

    return Config.from_dict(raw)
