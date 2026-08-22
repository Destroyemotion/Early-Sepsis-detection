"""FastAPI serving layer for early-stage sepsis detection.

Responsibilities:

1. ``POST /api/ingest``  -- accept partial, irregularly-timed vitals/labs.
2. Persist every reading with its exact timestamp in MongoDB, as a native
   **time-series collection** (falling back to a regular indexed collection on
   MongoDB < 5.0).
3. ``GET  /api/patients/{id}/hourly`` -- reconcile the high-frequency stream
   down to the strict 1-hour grid the LightGBM model was trained on, via
   :func:`api.resampling.resample_to_hourly`.
4. ``GET  /api/patients/{id}/predict`` -- run the trained LightGBM model over
   that hourly frame and return the current risk score, an ALERT/OK verdict,
   the full risk trajectory, and the top contributing features.

CORS is enabled so the React dashboard in ``../frontend`` can call this
directly from the browser during development.

Run it
------
Note the ``cd backend`` -- the app lives under ``backend/api/``, and
``python -m uvicorn`` (not bare ``uvicorn``) guarantees the virtualenv's
interpreter is used::

    cd backend
    pip install -r requirements-api.txt
    python -m uvicorn api.main:app --reload --port 8000

MongoDB must be reachable first (the app fails fast if it is not)::

    docker run -d -p 27017:27017 --name sepsis-mongo mongo:7

Then open http://127.0.0.1:8000/docs for an interactive console.
From the project root, ``make mongo && make api`` does both steps.

Environment
-----------
==========================  =============================  ====================
Variable                    Default                        Meaning
==========================  =============================  ====================
``MONGODB_URI``             ``mongodb://localhost:27017``  Connection string
``MONGODB_DB``              ``sepsis``                     Database name
``USE_TIMESERIES``          ``true``                       Native TS collection
``LAB_FFILL_HOURS``         ``24``                         Lab staleness cutoff
``MAX_READINGS``            ``50000``                      Per-patient fetch cap
``MODEL_PATH``              ``artifacts/best_model_lightgbm.joblib``  Trained model
``CONFIG_PATH``             ``configs/default.yaml``       Feature config
``ALERT_THRESHOLD``         ``0.15``                       Risk cutoff for ALERT
``CORS_ORIGINS``            ``*``                          Comma-separated list
``LOG_LEVEL``               ``INFO``                       Logging verbosity
==========================  =============================  ====================

``ALERT_THRESHOLD`` defaults to 0.15 because that is where the offline
threshold sweep put sensitivity at 0.95 -- see
``artifacts/threshold_metrics_lightgbm.csv``. Missing a septic patient costs
far more than a false alarm, so the operating point favours recall.
"""

from __future__ import annotations

import logging
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path as FsPath
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Path, Query, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

try:  # `uvicorn api.main:app` from the project root (recommended)
    from api.resampling import (
        DEMOGRAPHIC_FIELDS,
        LAB_FIELDS,
        MEASUREMENT_FIELDS,
        TS_FIELD,
        hourly_coverage,
        resample_to_hourly,
    )
except ImportError:  # pragma: no cover - `uvicorn main:app` from inside api/
    from resampling import (  # type: ignore[no-redef]
        DEMOGRAPHIC_FIELDS,
        LAB_FIELDS,
        MEASUREMENT_FIELDS,
        TS_FIELD,
        hourly_coverage,
        resample_to_hourly,
    )

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pymongo import ASCENDING
from pymongo.errors import CollectionInvalid, PyMongoError

# --------------------------------------------------------------------------- #
# Configuration                                                                #
# --------------------------------------------------------------------------- #
MONGODB_URI: str = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DB: str = os.getenv("MONGODB_DB", "sepsis")
USE_TIMESERIES: bool = os.getenv("USE_TIMESERIES", "true").lower() in {"1", "true", "yes"}
LAB_FFILL_HOURS: int = int(os.getenv("LAB_FFILL_HOURS", "24"))
MAX_READINGS: int = int(os.getenv("MAX_READINGS", "50000"))
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()

# Model serving. Paths are relative to `backend/` (the directory you run
# `python -m uvicorn api.main:app` from), resolved via BACKEND_DIR so the app
# also works when launched from elsewhere.
BACKEND_DIR: FsPath = FsPath(__file__).resolve().parent.parent

# `src` is imported lazily inside the prediction helpers. Putting backend/ on
# the path here means the API still starts correctly when launched from a
# different working directory (a systemd unit, a container ENTRYPOINT, ...),
# not just from inside backend/.
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

MODEL_PATH: FsPath = FsPath(
    os.getenv("MODEL_PATH", str(BACKEND_DIR / "artifacts" / "best_model_lightgbm.joblib"))
)
CONFIG_PATH: FsPath = FsPath(
    os.getenv("CONFIG_PATH", str(BACKEND_DIR / "configs" / "default.yaml"))
)
# 0.15 == the 0.95-sensitivity operating point from the offline threshold sweep.
ALERT_THRESHOLD: float = float(os.getenv("ALERT_THRESHOLD", "0.15"))

# React dev server runs on a different origin (5173/3000), so the browser
# needs an explicit CORS allowance. Default "*" is fine for a local demo;
# set CORS_ORIGINS to a real list before exposing this anywhere.
CORS_ORIGINS: List[str] = [
    o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()
]

READINGS_COLLECTION = "readings"
PATIENTS_COLLECTION = "patients"
META_FIELD = "meta"  # time-series metaField; holds {"patient_id": ...}
LABEL_COL = "SepsisLabel"  # placeholder column build_feature_matrix requires

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
)
logger = logging.getLogger("sepsis.api")


# --------------------------------------------------------------------------- #
# Pydantic schemas                                                             #
# --------------------------------------------------------------------------- #
class ReadingIn(BaseModel):
    """A single partial observation for one patient at one instant.

    Every clinical field is optional, so a monitor posting only
    ``{"HR": 96, "SBP": 104}`` and a lab analyser posting only
    ``{"Lactate": 3.1}`` use the same endpoint. Bounds are loose
    physiological sanity limits -- they reject transcription errors and unit
    mix-ups (e.g. Temp in Fahrenheit) without rejecting genuinely sick
    patients.

    ``extra="forbid"`` makes typos loud: posting ``"HeartRate"`` returns 422
    rather than silently storing a field the model will never read.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    patient_id: str = Field(..., min_length=1, max_length=64,
                            description="Stable patient identifier (grouping key).")
    timestamp: datetime = Field(...,
                                description="ISO 8601 instant, e.g. 2026-08-22T14:05:00Z. "
                                            "Naive values are assumed to be UTC.")

    # --- Vitals (~5 min cadence) ---
    HR: Optional[float] = Field(None, ge=0, le=350, description="Heart rate (bpm)")
    O2Sat: Optional[float] = Field(None, ge=0, le=100, description="SpO2 (%)")
    Temp: Optional[float] = Field(None, ge=20, le=45, description="Temperature (deg C)")
    SBP: Optional[float] = Field(None, ge=0, le=300, description="Systolic BP (mmHg)")
    DBP: Optional[float] = Field(None, ge=0, le=250, description="Diastolic BP (mmHg)")
    MAP: Optional[float] = Field(None, ge=0, le=250, description="Mean arterial pressure")
    Resp: Optional[float] = Field(None, ge=0, le=80, description="Respiratory rate")

    # --- Derived haemodynamics (~10 min cadence) ---
    ShockIndex: Optional[float] = Field(None, ge=0, le=10, description="HR / SBP")
    PulsePressure: Optional[float] = Field(None, ge=0, le=250, description="SBP - DBP")

    # --- Labs (~4 h) ---
    Lactate: Optional[float] = Field(None, ge=0, le=40, description="mmol/L")
    WBC: Optional[float] = Field(None, ge=0, le=250, description="10^3/uL")
    Creatinine: Optional[float] = Field(None, ge=0, le=30, description="mg/dL")
    Platelets: Optional[float] = Field(None, ge=0, le=2000, description="10^3/uL")

    # --- Labs (~12 h) ---
    Bilirubin_total: Optional[float] = Field(None, ge=0, le=60, description="mg/dL")

    # --- Additional labs, accepted if available ---
    BUN: Optional[float] = Field(None, ge=0, le=300)
    Glucose: Optional[float] = Field(None, ge=0, le=1500)
    Potassium: Optional[float] = Field(None, ge=0, le=15)
    Hct: Optional[float] = Field(None, ge=0, le=75)
    Hgb: Optional[float] = Field(None, ge=0, le=30)

    @field_validator("timestamp")
    @classmethod
    def _normalise_to_utc(cls, value: datetime) -> datetime:
        """Store one canonical timezone.

        Mixed offsets across devices would otherwise reorder a patient's
        history and corrupt every trailing rolling window downstream.
        """
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def _require_at_least_one_measurement(self) -> "ReadingIn":
        if not self.measurements():
            raise ValueError(
                "at least one clinical measurement is required; got only "
                "patient_id and timestamp"
            )
        return self

    def measurements(self) -> Dict[str, float]:
        """Only the fields actually supplied -- never write NaN placeholders.

        Storing explicit nulls would make a lab look *observed-but-unknown*,
        which breaks the forward-fill staleness logic at resample time.
        """
        return {
            name: float(getattr(self, name))
            for name in MEASUREMENT_FIELDS
            if getattr(self, name, None) is not None
        }


class PatientIn(BaseModel):
    """Static attributes. Needed for feature parity with training."""

    model_config = ConfigDict(extra="forbid")

    Age: Optional[float] = Field(None, ge=0, le=120)
    Gender: Optional[int] = Field(None, ge=0, le=1, description="0 = female, 1 = male")
    HospAdmTime: Optional[float] = Field(
        None, description="Hours between hospital and ICU admission (usually negative)."
    )


class IngestResponse(BaseModel):
    status: str = "ok"
    patient_id: str
    timestamp: datetime
    fields_stored: List[str]


class BatchIngestResponse(BaseModel):
    status: str = "ok"
    inserted: int
    patients: List[str]


class HourlyResponse(BaseModel):
    patient_id: str
    n_readings: int
    n_hours: int
    columns: List[str]
    coverage: Dict[str, float] = Field(
        default_factory=dict,
        description="Fraction of hourly rows carrying an observation, per signal.",
    )
    rows: List[Dict[str, Any]]


# --------------------------------------------------------------------------- #
# Database wiring                                                              #
# --------------------------------------------------------------------------- #
async def _ensure_collections(db: AsyncIOMotorDatabase) -> None:
    """Create the readings collection (time-series when supported) + indexes.

    A native time-series collection is strongly preferred over appending to an
    array inside one patient document: a 5-minute vitals feed produces ~288
    readings/day/signal, and an unbounded array will eventually hit MongoDB's
    16 MB per-document ceiling *and* force a full-document rewrite on every
    insert. Time-series collections give columnar compression and an implicit
    index on (metaField, timeField), which is exactly our access pattern
    ("all readings for this patient, in time order").
    """
    existing = await db.list_collection_names()

    if READINGS_COLLECTION not in existing:
        if USE_TIMESERIES:
            try:
                await db.create_collection(
                    READINGS_COLLECTION,
                    timeseries={
                        "timeField": TS_FIELD,
                        "metaField": META_FIELD,
                        "granularity": "minutes",  # matches a ~5 min cadence
                    },
                )
                logger.info("Created time-series collection %r.", READINGS_COLLECTION)
            except (CollectionInvalid, PyMongoError) as exc:
                # MongoDB < 5.0, or an unsupported deployment: degrade cleanly.
                logger.warning(
                    "Time-series collection unavailable (%s); falling back to a "
                    "regular collection with a compound index.", exc,
                )
                await db[READINGS_COLLECTION].create_index(
                    [(f"{META_FIELD}.patient_id", ASCENDING), (TS_FIELD, ASCENDING)],
                    name="patient_time_idx",
                )
        else:
            await db[READINGS_COLLECTION].create_index(
                [(f"{META_FIELD}.patient_id", ASCENDING), (TS_FIELD, ASCENDING)],
                name="patient_time_idx",
            )
            logger.info("Created regular collection %r with index.", READINGS_COLLECTION)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Open one shared Motor client for the process; close it on shutdown."""
    logger.info("Connecting to MongoDB at %s (db=%s)...", MONGODB_URI, MONGODB_DB)
    client = AsyncIOMotorClient(MONGODB_URI, serverSelectionTimeoutMS=5000, tz_aware=True)
    try:
        await client.admin.command("ping")
        logger.info("MongoDB connection established.")
    except PyMongoError as exc:
        # Fail fast and loudly: a silent no-op database is the worst outcome.
        logger.error("Cannot reach MongoDB at %s: %s", MONGODB_URI, exc)
        raise RuntimeError(
            f"MongoDB is not reachable at {MONGODB_URI}. Start it "
            f"(e.g. `docker run -d -p 27017:27017 mongo:7`) or set MONGODB_URI."
        ) from exc

    db = client[MONGODB_DB]
    await _ensure_collections(db)
    app.state.mongo_client = client
    app.state.db = db
    try:
        yield
    finally:
        client.close()
        logger.info("MongoDB connection closed.")


app = FastAPI(
    title="Sepsis Detection API",
    version="0.2.0",
    description=(
        "Ingests irregular, high-frequency vitals and sparse labs, preserves "
        "exact timestamps, reconciles them to the hourly grid the sepsis model "
        "expects, and serves LightGBM risk predictions."
    ),
    lifespan=lifespan,
)

# Must be added before the app starts serving. allow_credentials is False
# because we use "*" by default and the two are mutually exclusive per spec.
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_db() -> AsyncIOMotorDatabase:
    db = getattr(app.state, "db", None)
    if db is None:  # pragma: no cover - only if lifespan did not run
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database not initialised.",
        )
    return db


# --------------------------------------------------------------------------- #
# Ingestion                                                                    #
# --------------------------------------------------------------------------- #
def _to_document(reading: ReadingIn) -> Dict[str, Any]:
    """Shape one reading as a time-series document.

    One document per event, with only the fields that were supplied. The
    patient id lives in ``meta`` because that is the time-series metaField --
    the dimension MongoDB clusters and indexes on.
    """
    return {
        TS_FIELD: reading.timestamp,
        META_FIELD: {"patient_id": reading.patient_id},
        **reading.measurements(),
    }


@app.post("/api/ingest", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def ingest(reading: ReadingIn) -> IngestResponse:
    """Append one partial reading, preserving its exact timestamp."""
    db = get_db()
    document = _to_document(reading)
    try:
        await db[READINGS_COLLECTION].insert_one(document)
    except PyMongoError as exc:
        logger.exception("Insert failed for patient %s", reading.patient_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Failed to persist reading: {exc}",
        ) from exc

    stored = sorted(reading.measurements())
    logger.debug("Stored %s for patient %s at %s",
                 stored, reading.patient_id, reading.timestamp)
    return IngestResponse(
        patient_id=reading.patient_id,
        timestamp=reading.timestamp,
        fields_stored=stored,
    )


@app.post("/api/ingest/batch", response_model=BatchIngestResponse,
          status_code=status.HTTP_201_CREATED)
async def ingest_batch(readings: List[ReadingIn]) -> BatchIngestResponse:
    """Bulk-append readings -- useful for replaying a historical stay.

    Validation is all-or-nothing: FastAPI rejects the whole payload with 422 if
    any element is malformed, so a partially-written stay can't occur.
    """
    if not readings:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="readings must be a non-empty list",
        )

    db = get_db()
    documents = [_to_document(r) for r in readings]
    try:
        result = await db[READINGS_COLLECTION].insert_many(documents, ordered=False)
    except PyMongoError as exc:
        logger.exception("Bulk insert failed (%d documents)", len(documents))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Failed to persist readings: {exc}",
        ) from exc

    patients = sorted({r.patient_id for r in readings})
    logger.info("Bulk-inserted %d readings for %d patient(s).",
                len(result.inserted_ids), len(patients))
    return BatchIngestResponse(inserted=len(result.inserted_ids), patients=patients)


@app.put("/api/patients/{patient_id}", status_code=status.HTTP_200_OK)
async def upsert_patient(
    payload: PatientIn,
    patient_id: str = Path(..., min_length=1, max_length=64),
) -> Dict[str, Any]:
    """Store static attributes (Age, Gender, HospAdmTime).

    These are per-stay constants, so they belong in their own document rather
    than being repeated on every reading -- but the model was trained with
    them, so they are merged back in at resample time.
    """
    db = get_db()
    fields = payload.model_dump(exclude_none=True)
    if not fields:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"provide at least one of {DEMOGRAPHIC_FIELDS}",
        )
    try:
        await db[PATIENTS_COLLECTION].update_one(
            {"_id": patient_id}, {"$set": fields}, upsert=True
        )
    except PyMongoError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Failed to upsert patient: {exc}",
        ) from exc
    return {"status": "ok", "patient_id": patient_id, "fields": sorted(fields)}


# --------------------------------------------------------------------------- #
# Retrieval                                                                    #
# --------------------------------------------------------------------------- #
async def _fetch_readings(
    db: AsyncIOMotorDatabase, patient_id: str, limit: int = MAX_READINGS
) -> List[Dict[str, Any]]:
    """All readings for one patient, oldest first.

    Sorting in MongoDB (not pandas) lets the time-series index do the work.
    """
    cursor = (
        db[READINGS_COLLECTION]
        .find({f"{META_FIELD}.patient_id": patient_id}, projection={"_id": 0})
        .sort(TS_FIELD, ASCENDING)
    )
    return await cursor.to_list(length=limit)


async def _fetch_demographics(
    db: AsyncIOMotorDatabase, patient_id: str
) -> Dict[str, Any]:
    doc = await db[PATIENTS_COLLECTION].find_one({"_id": patient_id}) or {}
    return {k: v for k, v in doc.items() if k in DEMOGRAPHIC_FIELDS}


@app.get("/api/patients", response_model=List[str])
async def list_patients() -> List[str]:
    """Distinct patient ids seen by the ingestion endpoint."""
    db = get_db()
    ids = await db[READINGS_COLLECTION].distinct(f"{META_FIELD}.patient_id")
    return sorted(str(i) for i in ids)


@app.get("/api/patients/{patient_id}/readings")
async def get_readings(
    patient_id: str = Path(..., min_length=1, max_length=64),
    limit: int = Query(MAX_READINGS, ge=1, le=MAX_READINGS),
) -> Dict[str, Any]:
    """Raw readings exactly as ingested -- the audit trail."""
    db = get_db()
    docs = await _fetch_readings(db, patient_id, limit=limit)
    if not docs:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No readings for patient {patient_id!r}.",
        )
    for doc in docs:  # flatten meta for a friendlier payload
        doc.pop(META_FIELD, None)
    return {"patient_id": patient_id, "n_readings": len(docs), "readings": docs}


@app.get("/api/patients/{patient_id}/hourly", response_model=HourlyResponse)
async def get_hourly(
    patient_id: str = Path(..., min_length=1, max_length=64),
    rule: str = Query("1h", description="Target frequency; '1h' matches the model."),
    lab_ffill_hours: int = Query(LAB_FFILL_HOURS, ge=0, le=168),
) -> HourlyResponse:
    """The frequency-mismatch fix: raw stream -> strict hourly grid.

    This is the frame to hand to ``src.features.build_feature_matrix``, which
    appends the domain and trailing-rolling features the model consumes.
    """
    db = get_db()
    docs = await _fetch_readings(db, patient_id)
    if not docs:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No readings for patient {patient_id!r}.",
        )

    demographics = await _fetch_demographics(db, patient_id)

    try:
        hourly = resample_to_hourly(
            docs,
            rule=rule,
            lab_ffill_limit_hours=lab_ffill_hours,
            demographics=demographics,
            patient_id=patient_id,
        )
    except (ValueError, KeyError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not resample readings: {exc}",
        ) from exc

    # NaN is not valid JSON; None round-trips correctly to the client.
    payload = hourly.astype(object).where(pd.notna(hourly), None).to_dict("records")

    return HourlyResponse(
        patient_id=patient_id,
        n_readings=len(docs),
        n_hours=len(hourly),
        columns=list(hourly.columns),
        coverage=hourly_coverage(hourly),
        rows=payload,
    )


# --------------------------------------------------------------------------- #
# Prediction                                                                   #
# --------------------------------------------------------------------------- #
class FeatureContribution(BaseModel):
    feature: str
    value: Optional[float] = None
    contribution: float = Field(
        ..., description="Signed push on the log-odds. Positive = raises risk."
    )


class RiskPoint(BaseModel):
    hour: int
    ts: Optional[datetime] = None
    risk: float


class PredictResponse(BaseModel):
    patient_id: str
    risk: float = Field(..., description="Sepsis probability for the most recent hour.")
    verdict: str = Field(..., description="ALERT or OK, relative to `threshold`.")
    threshold: float
    n_readings: int
    n_hours: int
    latest_hour: int
    latest_ts: Optional[datetime] = None
    model_name: str
    prediction_horizon_hours: Optional[int] = Field(
        None, description="How far ahead of onset the model was trained to fire."
    )
    n_features: int
    features_observed: int = Field(
        ..., description="Non-NaN features in the scored row -- a data-quality signal."
    )
    trajectory: List[RiskPoint] = Field(default_factory=list)
    top_features: List[FeatureContribution] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)

    # `model_name` would otherwise collide with Pydantic's protected namespace.
    model_config = ConfigDict(protected_namespaces=())


@lru_cache(maxsize=1)
def _load_model() -> Tuple[Any, Dict[str, Any]]:
    """Load the joblib bundle once per process and cache it.

    ``src.evaluate.save_model`` writes ``{"model": ..., "metadata": {...}}``,
    where metadata carries the exact ``feature_names`` used at fit time. That
    list is the contract: we reindex to it so a column that happens to be
    absent at serving time becomes NaN (which LightGBM handles natively)
    instead of silently shifting every downstream column.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained model at {MODEL_PATH}. Run `python main.py demo` "
            f"from the backend/ directory first."
        )
    import joblib  # lazy: keeps the ingestion path importable without it

    bundle = joblib.load(MODEL_PATH)
    if isinstance(bundle, dict) and "model" in bundle:
        model = bundle["model"]
        metadata = bundle.get("metadata") or {}
    else:  # a bare estimator was pickled
        model, metadata = bundle, {}

    feature_names = metadata.get("feature_names")
    if not feature_names:
        raise RuntimeError(
            f"Model bundle at {MODEL_PATH} has no `feature_names` metadata; "
            f"cannot guarantee train/serve column alignment. Retrain."
        )
    logger.info(
        "Loaded %s (%d features) from %s",
        metadata.get("model_name", type(model).__name__), len(feature_names), MODEL_PATH,
    )
    return model, metadata


@lru_cache(maxsize=1)
def _features_config() -> Any:
    """The same FeaturesConfig used at training time.

    Reusing the YAML rather than hardcoding rolling windows here is what keeps
    the serving feature set identical to the training one.
    """
    from src.config import load_config

    cfg = load_config(str(CONFIG_PATH) if CONFIG_PATH.exists() else None)
    return cfg.features


def _build_serving_matrix(hourly: pd.DataFrame, feature_names: List[str]) -> pd.DataFrame:
    """Hourly frame -> model-ready matrix, aligned to training columns.

    ``build_feature_matrix`` insists on a label column because it is shared
    with the training path, so we inject a throwaway one. The label is never
    read for prediction -- only ``X`` is used.
    """
    from src import features as feat_mod

    work = hourly.copy()
    if LABEL_COL not in work.columns:
        work[LABEL_COL] = 0

    X, _y, _groups, _names = feat_mod.build_feature_matrix(work, _features_config())
    # Reindex, don't reorder-and-hope: guarantees exact train/serve parity.
    return X.reindex(columns=feature_names)


def _predict_proba(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Risk in [0, 1] for every row, across estimator flavours."""
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X))
        return proba[:, 1] if proba.ndim == 2 and proba.shape[1] > 1 else proba.ravel()
    return np.asarray(model.predict(X)).ravel()


def _top_contributions(
    model: Any, X: pd.DataFrame, feature_names: List[str], k: int = 8
) -> List[FeatureContribution]:
    """Per-patient explanation for the most recent hour.

    LightGBM can emit exact SHAP values itself via ``pred_contrib=True``, so we
    get a real per-row attribution without importing the `shap` package. If the
    booster is unavailable we fall back to the global SHAP ranking computed at
    training time, which is less precise but never wrong-headed.
    """
    row = X.iloc[[-1]]
    try:
        booster = getattr(model, "booster_", None) or getattr(model, "_Booster", None)
        if booster is not None:
            contrib = np.asarray(booster.predict(row.values, pred_contrib=True)).ravel()
            # Last element is the expected-value/bias term, not a feature.
            contrib = contrib[: len(feature_names)]
            order = np.argsort(np.abs(contrib))[::-1][:k]
            out: List[FeatureContribution] = []
            for i in order:
                raw = row.iloc[0, i]
                out.append(
                    FeatureContribution(
                        feature=feature_names[i],
                        value=None if pd.isna(raw) else float(raw),
                        contribution=float(contrib[i]),
                    )
                )
            return out
    except Exception as exc:  # pragma: no cover - explanation is best-effort
        logger.warning("Per-row contributions unavailable (%s); using global SHAP.", exc)

    importance_csv = BACKEND_DIR / "artifacts" / "shap_feature_importance.csv"
    if not importance_csv.exists():
        return []
    imp = pd.read_csv(importance_csv).head(k)
    value_col = next((c for c in ("feature", "Feature", "name") if c in imp.columns), None)
    score_col = next(
        (c for c in ("mean_abs_shap", "importance", "value") if c in imp.columns), None
    )
    if value_col is None or score_col is None:
        return []
    out = []
    for _, r in imp.iterrows():
        name = str(r[value_col])
        raw = row.iloc[0][name] if name in row.columns else None
        out.append(
            FeatureContribution(
                feature=name,
                value=None if raw is None or pd.isna(raw) else float(raw),
                contribution=float(r[score_col]),
            )
        )
    return out


@app.get("/api/patients/{patient_id}/predict", response_model=PredictResponse)
async def predict(
    patient_id: str = Path(..., min_length=1, max_length=64),
    threshold: float = Query(
        ALERT_THRESHOLD, ge=0.0, le=1.0,
        description="Risk at/above which the verdict becomes ALERT.",
    ),
    lab_ffill_hours: int = Query(LAB_FFILL_HOURS, ge=0, le=168),
    trajectory: bool = Query(True, description="Include the per-hour risk curve."),
) -> PredictResponse:
    """Score a patient's full history and return the current sepsis risk.

    The pipeline is: raw readings -> hourly grid -> trailing rolling features
    -> LightGBM. Every step is backward-looking only, so the score for hour *t*
    uses nothing from hour *t+1*.
    """
    db = get_db()
    docs = await _fetch_readings(db, patient_id)
    if not docs:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No readings for patient {patient_id!r}.",
        )

    demographics = await _fetch_demographics(db, patient_id)
    warnings: List[str] = []

    try:
        model, metadata = _load_model()
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc

    feature_names: List[str] = list(metadata["feature_names"])

    try:
        hourly = resample_to_hourly(
            docs,
            lab_ffill_limit_hours=lab_ffill_hours,
            demographics=demographics,
            patient_id=patient_id,
        )
        X = _build_serving_matrix(hourly, feature_names)
        risks = _predict_proba(model, X)
    except (ValueError, KeyError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not score patient: {exc}",
        ) from exc
    except ImportError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model dependency missing: {exc}. "
                   f"Install with `pip install -r requirements.txt`.",
        ) from exc

    if not len(risks):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Resampling produced no hourly rows to score.",
        )

    latest_risk = float(risks[-1])
    last_row = X.iloc[-1]
    observed = int(last_row.notna().sum())

    # Warn rather than silently under-perform: an almost-empty feature row
    # still produces a confident-looking number.
    if observed < len(feature_names) * 0.25:
        warnings.append(
            f"Only {observed}/{len(feature_names)} features observed in the "
            f"scored hour -- risk estimate is weakly supported."
        )
    if len(hourly) < 4:
        warnings.append(
            f"Only {len(hourly)} hour(s) of history; 3-, 6- and 12-hour rolling "
            f"features are still filling in."
        )
    if "Temp" in hourly.columns and hourly["Temp"].notna().sum() == 0:
        warnings.append(
            "No temperature ever ingested. Temp-derived features are among the "
            "model's strongest signals, so risk is likely underestimated."
        )

    traj: List[RiskPoint] = []
    if trajectory:
        ts_series = hourly[TS_FIELD] if TS_FIELD in hourly.columns else None
        for i, r in enumerate(risks):
            traj.append(
                RiskPoint(
                    hour=int(hourly["hour"].iloc[i]),
                    ts=None if ts_series is None else ts_series.iloc[i].to_pydatetime(),
                    risk=float(r),
                )
            )

    latest_ts = (
        hourly[TS_FIELD].iloc[-1].to_pydatetime() if TS_FIELD in hourly.columns else None
    )

    logger.info(
        "Scored %s: risk=%.4f (%s) over %d hours, %d/%d features observed.",
        patient_id, latest_risk,
        "ALERT" if latest_risk >= threshold else "OK",
        len(hourly), observed, len(feature_names),
    )

    return PredictResponse(
        patient_id=patient_id,
        risk=latest_risk,
        verdict="ALERT" if latest_risk >= threshold else "OK",
        threshold=threshold,
        n_readings=len(docs),
        n_hours=len(hourly),
        latest_hour=int(hourly["hour"].iloc[-1]),
        latest_ts=latest_ts,
        model_name=str(metadata.get("model_name", type(model).__name__)),
        prediction_horizon_hours=metadata.get("prediction_horizon_hours"),
        n_features=len(feature_names),
        features_observed=observed,
        trajectory=traj,
        top_features=_top_contributions(model, X, feature_names),
        warnings=warnings,
    )


@app.get("/api/model")
async def model_info() -> Dict[str, Any]:
    """Model card for the dashboard header: name, metrics, feature count."""
    try:
        model, metadata = _load_model()
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    return {
        "model_name": metadata.get("model_name", type(model).__name__),
        "n_features": len(metadata.get("feature_names", [])),
        "prediction_horizon_hours": metadata.get("prediction_horizon_hours"),
        "oof_auroc": metadata.get("oof_auroc"),
        "oof_auprc": metadata.get("oof_auprc"),
        "default_threshold": ALERT_THRESHOLD,
    }


# --------------------------------------------------------------------------- #
# Health                                                                       #
# --------------------------------------------------------------------------- #
@app.get("/health")
async def health() -> Dict[str, Any]:
    """Liveness + database reachability, for compose/k8s probes."""
    db = get_db()
    try:
        await db.client.admin.command("ping")
        db_ok = True
    except PyMongoError:
        db_ok = False
    return {
        "status": "ok" if db_ok else "degraded",
        "mongodb": db_ok,
        "database": MONGODB_DB,
        "timeseries": USE_TIMESERIES,
        "lab_ffill_hours": LAB_FFILL_HOURS,
    }


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
