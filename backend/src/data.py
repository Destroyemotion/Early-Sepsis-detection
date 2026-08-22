"""Data layer: synthetic generator, PhysioNet 2019 loader, and labelling.

This module is deliberately free of any heavy ML dependency (only numpy /
pandas) so that data generation, ingestion and label construction can be run
and unit-tested without scikit-learn, XGBoost, LightGBM or SHAP installed.

Canonical schema
-----------------
Every DataFrame produced here shares one schema:

- ``patient_id``   -- group key; a patient's rows are contiguous & time-ordered.
- ``hour``         -- 0-based within-patient hour index (used for rolling & labels).
- ``ICULOS``       -- ICU length-of-stay so far (PhysioNet convention, == hour + 1).
- vital columns    -- :data:`VITAL_COLUMNS`.
- lab columns      -- :data:`LAB_COLUMNS` (sparsely populated; NaN elsewhere).
- demographics     -- ``Age``, ``Gender``, ``HospAdmTime``.
- ``SepsisLabel``  -- 0/1 target after :func:`apply_label_horizon`.
- ``_sepsis_onset_hour`` -- ground-truth clinical onset hour (NaN if never septic).
  Kept only for synthetic data so labels can be recomputed at any horizon; it is
  never used as a model feature.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Canonical column names (aligned with PhysioNet 2019 where applicable)        #
# --------------------------------------------------------------------------- #
ID_COL: str = "patient_id"
HOUR_COL: str = "hour"
TIME_COL: str = "ICULOS"
LABEL_COL: str = "SepsisLabel"
ONSET_COL: str = "_sepsis_onset_hour"

VITAL_COLUMNS: List[str] = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
LAB_COLUMNS: List[str] = [
    "Lactate", "WBC", "Creatinine", "Platelets", "Bilirubin_total",
    "BUN", "Glucose", "Potassium", "Hct", "Hgb",
]
DEMOGRAPHIC_COLUMNS: List[str] = ["Age", "Gender", "HospAdmTime"]

# Columns that must never leak into the feature matrix.
NON_FEATURE_COLUMNS: List[str] = [ID_COL, HOUR_COL, LABEL_COL, ONSET_COL]


# --------------------------------------------------------------------------- #
# Clinical priors for the synthetic generator                                  #
# --------------------------------------------------------------------------- #
# Each vital: (baseline_mean, baseline_sd, ar1_noise_sd, full_severity_delta).
_VITAL_PRIORS: Dict[str, tuple] = {
    "HR":    (82.0, 9.0, 2.5, +32.0),   # tachycardia
    "O2Sat": (97.5, 1.3, 0.6, -4.5),    # desaturation
    "Temp":  (36.9, 0.30, 0.12, +1.3),  # fever
    "SBP":   (121.0, 11.0, 3.0, -26.0), # hypotension
    "DBP":   (74.0, 8.0, 2.0, -14.0),
    "Resp":  (16.0, 2.2, 0.9, +8.0),    # tachypnea
}

# Each lab: (baseline_mean, baseline_sd, full_severity_delta, floor, ceil).
_LAB_PRIORS: Dict[str, tuple] = {
    "Lactate":         (1.2, 0.4, +4.2, 0.3, 20.0),
    "WBC":             (8.0, 2.0, +9.0, 0.5, 60.0),
    "Creatinine":      (1.0, 0.25, +1.6, 0.2, 12.0),
    "Platelets":       (250.0, 55.0, -120.0, 5.0, 700.0),
    "Bilirubin_total": (0.7, 0.25, +2.2, 0.1, 30.0),
    "BUN":             (15.0, 5.0, +22.0, 2.0, 150.0),
    "Glucose":         (110.0, 20.0, +45.0, 40.0, 500.0),
    "Potassium":       (4.0, 0.4, +0.7, 2.5, 7.5),
    "Hct":             (40.0, 4.0, -5.5, 15.0, 60.0),
    "Hgb":             (13.5, 1.5, -2.2, 4.0, 20.0),
}


# --------------------------------------------------------------------------- #
# Synthetic generation                                                         #
# --------------------------------------------------------------------------- #
def _ar1_series(
    rng: np.random.Generator,
    n: int,
    mean: float,
    sd: float,
    noise_sd: float,
) -> np.ndarray:
    """Generate an AR(1) sequence drifting around ``mean`` (physiologic wander)."""
    out = np.empty(n, dtype=float)
    out[0] = rng.normal(mean, sd)
    phi = 0.85
    for t in range(1, n):
        out[t] = mean + phi * (out[t - 1] - mean) + rng.normal(0.0, noise_sd)
    return out


def _severity_curve(n_hours: int, onset: int, ramp: int) -> np.ndarray:
    """Return a 0..1 severity ramp rising to onset and persisting afterwards."""
    hours = np.arange(n_hours)
    sev = (hours - (onset - ramp)) / float(ramp)
    return np.clip(sev, 0.0, 1.0)


def _simulate_patient(
    pid: int,
    rng: np.random.Generator,
    *,
    min_hours: int,
    max_hours: int,
    is_septic: bool,
    missing_vital_rate: float,
    lab_measure_every: int,
) -> pd.DataFrame:
    """Simulate a single patient's hourly record as a long DataFrame chunk."""
    n_hours = int(rng.integers(min_hours, max_hours + 1))

    if is_septic:
        # Onset late enough to leave pre-onset history, early enough to be seen.
        onset = int(rng.integers(max(3, min_hours // 2), max(4, n_hours - 1)))
        ramp = int(rng.integers(4, 11))
        severity = _severity_curve(n_hours, onset, ramp)
    else:
        onset = -1
        severity = np.zeros(n_hours, dtype=float)

    chunk: Dict[str, np.ndarray] = {}

    # ---- vitals ---------------------------------------------------------- #
    for name, (mu, sd, noise, delta) in _VITAL_PRIORS.items():
        base = _ar1_series(rng, n_hours, mu, sd, noise)
        series = base + severity * delta
        if name == "O2Sat":
            series = np.clip(series, 70.0, 100.0)
        elif name == "Temp":
            series = np.clip(series, 33.0, 42.0)
        else:
            series = np.clip(series, 1.0, None)
        chunk[name] = series

    # Recompute MAP from SBP/DBP so it is internally consistent, then jitter.
    chunk["MAP"] = (chunk["SBP"] + 2.0 * chunk["DBP"]) / 3.0 + rng.normal(0, 1.5, n_hours)

    # Randomly drop some vital readings to mimic real missingness.
    for name in VITAL_COLUMNS:
        drop = rng.random(n_hours) < missing_vital_rate
        chunk[name] = np.where(drop, np.nan, chunk[name])

    # ---- labs (sparse) --------------------------------------------------- #
    for name, (mu, sd, delta, floor, ceil) in _LAB_PRIORS.items():
        true_vals = np.clip(mu + rng.normal(0, sd, n_hours) + severity * delta, floor, ceil)
        # Measurement times: hour 0, then ~every `lab_measure_every` hours w/ jitter.
        measured = np.zeros(n_hours, dtype=bool)
        t = 0
        while t < n_hours:
            measured[t] = True
            step = max(1, int(rng.poisson(lab_measure_every)) + int(rng.integers(-2, 3)))
            t += step
        # Sicker patients get sampled a little more often.
        if is_septic:
            extra = (rng.random(n_hours) < 0.15) & (severity > 0.3)
            measured |= extra
        observed = np.where(measured, true_vals, np.nan)
        chunk[name] = observed

    # ---- demographics & bookkeeping ------------------------------------- #
    age = float(np.clip(rng.normal(64, 16), 18, 95))
    gender = int(rng.integers(0, 2))
    hosp_adm_time = float(-rng.uniform(0, 48))  # hours before ICU admission

    df = pd.DataFrame(chunk)
    df.insert(0, ID_COL, pid)
    df.insert(1, HOUR_COL, np.arange(n_hours, dtype=int))
    df[TIME_COL] = df[HOUR_COL] + 1  # ICULOS
    df["Age"] = age
    df["Gender"] = gender
    df["HospAdmTime"] = hosp_adm_time
    df[ONSET_COL] = float(onset) if is_septic else np.nan
    return df


def generate_synthetic_dataset(
    n_patients: int = 2000,
    sepsis_prevalence: float = 0.08,
    *,
    min_hours: int = 8,
    max_hours: int = 72,
    missing_vital_rate: float = 0.05,
    lab_measure_every: int = 8,
    prediction_horizon_hours: int = 6,
    positive_persists: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic synthetic hourly ICU dataset.

    Vitals drift via AR(1) noise; septic patients additionally ramp toward a
    clinical onset (tachycardia, hypotension, rising lactate/creatinine, falling
    platelets, etc.). Labs are sparsely sampled. Labels are applied at the given
    prediction horizon via :func:`apply_label_horizon`.

    Returns
    -------
    pandas.DataFrame
        Long-format hourly records in the canonical schema, sorted by
        ``patient_id`` then ``hour``.
    """
    if n_patients < 1:
        raise ValueError("n_patients must be >= 1.")
    rng = np.random.default_rng(seed)

    n_septic = int(round(n_patients * sepsis_prevalence))
    septic_flags = np.zeros(n_patients, dtype=bool)
    septic_flags[:n_septic] = True
    rng.shuffle(septic_flags)

    logger.info(
        "Generating %d synthetic patients (%d septic, prevalence=%.1f%%)...",
        n_patients, n_septic, 100.0 * n_septic / n_patients,
    )

    chunks: List[pd.DataFrame] = []
    for pid in range(n_patients):
        chunks.append(
            _simulate_patient(
                pid,
                rng,
                min_hours=min_hours,
                max_hours=max_hours,
                is_septic=bool(septic_flags[pid]),
                missing_vital_rate=missing_vital_rate,
                lab_measure_every=lab_measure_every,
            )
        )

    df = pd.concat(chunks, ignore_index=True)
    df = apply_label_horizon(
        df,
        prediction_horizon_hours=prediction_horizon_hours,
        positive_persists=positive_persists,
    )

    n_rows = len(df)
    n_pos = int(df[LABEL_COL].sum())
    logger.info(
        "Generated %d patient-hours; positive rate %.2f%% (horizon=%dh).",
        n_rows, 100.0 * n_pos / n_rows, prediction_horizon_hours,
    )
    return df


# --------------------------------------------------------------------------- #
# Labelling                                                                    #
# --------------------------------------------------------------------------- #
def apply_label_horizon(
    df: pd.DataFrame,
    prediction_horizon_hours: int = 6,
    positive_persists: bool = True,
) -> pd.DataFrame:
    """Compute :data:`LABEL_COL` from the ground-truth onset and a lead time.

    A septic patient is labelled positive from ``onset - horizon`` onward
    (clipped at hour 0). With ``positive_persists=True`` (PhysioNet convention)
    the label stays 1 through discharge; otherwise only the horizon window
    ``[onset - horizon, onset]`` is positive.

    Requires :data:`ONSET_COL`. For real PhysioNet data that already carries
    ``SepsisLabel`` but no onset column, use :func:`derive_onset_from_label`
    first if you wish to re-horizon it.
    """
    if ONSET_COL not in df.columns:
        raise KeyError(
            f"{ONSET_COL!r} column required to apply a label horizon. "
            "For pre-labelled real data, call derive_onset_from_label() first."
        )
    if prediction_horizon_hours < 0:
        raise ValueError("prediction_horizon_hours must be >= 0.")

    out = df.copy()
    onset = out[ONSET_COL].to_numpy(dtype=float)
    hour = out[HOUR_COL].to_numpy(dtype=float)

    has_onset = ~np.isnan(onset)
    start = onset - prediction_horizon_hours  # first positive hour
    if positive_persists:
        positive = has_onset & (hour >= start)
    else:
        positive = has_onset & (hour >= start) & (hour <= onset)

    out[LABEL_COL] = positive.astype(int)
    return out


def derive_onset_from_label(
    df: pd.DataFrame,
    physionet_lead_hours: int = 6,
) -> pd.DataFrame:
    """Reconstruct :data:`ONSET_COL` from an existing PhysioNet ``SepsisLabel``.

    PhysioNet labels are positive from ``t_sepsis - 6`` onward, so the clinical
    onset is ``(first positive hour) + physionet_lead_hours``. This lets real
    data be re-labelled at a different horizon via :func:`apply_label_horizon`.
    """
    if LABEL_COL not in df.columns:
        raise KeyError(f"{LABEL_COL!r} column required to derive onset.")

    out = df.copy().sort_values([ID_COL, HOUR_COL])

    def _onset(group: pd.DataFrame) -> float:
        pos = group.loc[group[LABEL_COL] == 1, HOUR_COL]
        if pos.empty:
            return np.nan
        return float(pos.min() + physionet_lead_hours)

    onset_map = out.groupby(ID_COL, sort=False).apply(_onset)
    out[ONSET_COL] = out[ID_COL].map(onset_map)
    return out


# --------------------------------------------------------------------------- #
# PhysioNet 2019 loader                                                        #
# --------------------------------------------------------------------------- #
def load_physionet(
    directory: str | Path,
    add_onset: bool = False,
    physionet_lead_hours: int = 6,
) -> pd.DataFrame:
    """Load a directory of PhysioNet 2019 pipe-delimited ``.psv`` files.

    Each file is one patient (the file stem becomes ``patient_id``). Files are
    assumed to be hourly and already time-ordered; a 0-based ``hour`` index is
    added. ``SepsisLabel`` is preserved as-is.

    Parameters
    ----------
    directory:
        Folder containing ``*.psv`` files (e.g. ``training_setA``).
    add_onset:
        If True, reconstruct :data:`ONSET_COL` from the provided label so the
        data can be re-horizoned with :func:`apply_label_horizon`.

    Raises
    ------
    FileNotFoundError
        If the directory does not exist or contains no ``.psv`` files.
    """
    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise FileNotFoundError(f"PhysioNet directory not found: {dir_path}")

    psv_files = sorted(dir_path.glob("*.psv"))
    if not psv_files:
        raise FileNotFoundError(f"No .psv files found in {dir_path}")

    logger.info("Loading %d PhysioNet .psv files from %s ...", len(psv_files), dir_path)

    frames: List[pd.DataFrame] = []
    for fp in psv_files:
        try:
            patient = pd.read_csv(fp, sep="|")
        except Exception as exc:  # noqa: BLE001 - want a per-file diagnostic
            raise ValueError(f"Failed to read {fp.name}: {exc}") from exc
        if patient.empty:
            logger.warning("Skipping empty file %s", fp.name)
            continue
        patient[ID_COL] = fp.stem
        patient[HOUR_COL] = np.arange(len(patient), dtype=int)
        frames.append(patient)

    if not frames:
        raise ValueError(f"All .psv files in {dir_path} were empty.")

    df = pd.concat(frames, ignore_index=True)

    if TIME_COL not in df.columns:
        df[TIME_COL] = df[HOUR_COL] + 1
    if LABEL_COL not in df.columns:
        logger.warning("%r not present in PhysioNet files; treating as unlabelled.", LABEL_COL)
        df[LABEL_COL] = 0

    if add_onset:
        df = derive_onset_from_label(df, physionet_lead_hours=physionet_lead_hours)

    logger.info("Loaded %d patient-hours across %d patients.",
                len(df), df[ID_COL].nunique())
    return df


# --------------------------------------------------------------------------- #
# CSV round-trip helpers                                                        #
# --------------------------------------------------------------------------- #
def save_dataset(df: pd.DataFrame, path: str | Path) -> Path:
    """Persist a dataset to CSV, creating parent directories as needed."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Wrote dataset (%d rows) to %s", len(df), out_path)
    return out_path


def read_dataset(path: str | Path) -> pd.DataFrame:
    """Load a dataset previously written by :func:`save_dataset`."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Dataset not found: {in_path}")
    df = pd.read_csv(in_path)
    missing = {ID_COL, HOUR_COL, LABEL_COL} - set(df.columns)
    if missing:
        raise ValueError(f"Dataset {in_path} missing required columns: {sorted(missing)}")
    return df
