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

import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path as FsPath
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Path, Query, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

try:  # `uvicorn api.main:app` from the project root (recommended)
    from api.clinical import (
        LAB_DISPLAY,
        display_name,
        humanise_feature,
        lab_status,
        news2,
        qsofa,
        risk_band,
        risk_score_0_100,
    )
    from api.resampling import (
        DEMOGRAPHIC_FIELDS,
        LAB_FIELDS,
        MEASUREMENT_FIELDS,
        TS_FIELD,
        hourly_coverage,
        resample_to_hourly,
    )
except ImportError:  # pragma: no cover - `uvicorn main:app` from inside api/
    from clinical import (  # type: ignore[no-redef]
        LAB_DISPLAY,
        display_name,
        humanise_feature,
        lab_status,
        news2,
        qsofa,
        risk_band,
        risk_score_0_100,
    )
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

# A patient with one or two hours on the grid has no 3/6/12-hour rolling
# features yet, so the model is extrapolating from an almost-empty row. It will
# still return a number, and that number looks just as authoritative as a
# well-supported one -- which is exactly the problem. Below this many hours we
# label the verdict INSUFFICIENT rather than pretending to triage.
MIN_HISTORY_HOURS: int = int(os.getenv("MIN_HISTORY_HOURS", "3"))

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
    """Static attributes. Needed for feature parity with training.

    ``Age``/``Gender``/``HospAdmTime`` are model inputs. ``display_name`` and
    ``bed`` are not: they exist only so the dashboard can label a row, and
    :func:`_fetch_demographics` filters them out before anything reaches the
    feature matrix. Keeping them here rather than in a second endpoint means a
    ward can be labelled in the same call that registers it.
    """

    model_config = ConfigDict(extra="forbid")

    Age: Optional[float] = Field(None, ge=0, le=120)
    Gender: Optional[int] = Field(None, ge=0, le=1, description="0 = female, 1 = male")
    HospAdmTime: Optional[float] = Field(
        None, description="Hours between hospital and ICU admission (usually negative)."
    )
    display_name: Optional[str] = Field(
        None, max_length=80,
        description="Label for the dashboard. Defaults to a title-cased patient id.",
    )
    bed: Optional[str] = Field(
        None, max_length=24, description="Bed or bay identifier, display only."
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
            detail=f"provide at least one of {DEMOGRAPHIC_FIELDS + ['display_name', 'bed']}",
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


async def _fetch_patient_doc(
    db: AsyncIOMotorDatabase, patient_id: str
) -> Dict[str, Any]:
    """The whole attributes document, display fields included.

    Separate from :func:`_fetch_demographics` on purpose: that one is the
    model's input and must stay filtered to ``DEMOGRAPHIC_FIELDS``, or a label
    someone typed into the ward list ends up as a feature column.
    """
    return await db[PATIENTS_COLLECTION].find_one({"_id": patient_id}) or {}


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
    verdict: str = Field(
        ..., description="ALERT, OK, or INSUFFICIENT when history is too short."
    )
    threshold: float
    sufficient_history: bool = Field(
        ...,
        description=(
            f"False when fewer than {MIN_HISTORY_HOURS} h are on the grid, i.e. the "
            "rolling-window features the model relies on are mostly empty."
        ),
    )
    min_history_hours: int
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


class ScoredHistory(NamedTuple):
    """Everything a scored patient's history yields, computed once.

    Both ``/api/patients/{id}/predict`` and ``/api/dashboard`` need the same
    hourly grid, the same aligned matrix and the same per-hour risks. Returning
    them together from one function is what keeps the two endpoints from
    drifting into two subtly different pipelines -- which is the failure mode
    that makes a dashboard disagree with the API it is built on.
    """

    hourly: pd.DataFrame
    X: pd.DataFrame
    risks: np.ndarray
    model: Any
    metadata: Dict[str, Any]
    feature_names: List[str]
    warnings: List[str]


def _score_history(
    docs: List[Dict[str, Any]],
    demographics: Dict[str, Any],
    patient_id: str,
    lab_ffill_hours: int,
) -> ScoredHistory:
    """Raw readings -> hourly grid -> aligned matrix -> per-hour risk.

    Pure CPU work with no ``await``, so callers serving more than one patient
    should hand the whole loop to a worker thread rather than blocking the
    event loop on LightGBM.

    Raises ``FileNotFoundError``/``RuntimeError`` when the model bundle is
    missing or unusable, ``ImportError`` when a model dependency is absent, and
    ``ValueError`` when the readings cannot be resampled into anything
    scoreable. The callers map those onto status codes.
    """
    model, metadata = _load_model()
    feature_names: List[str] = list(metadata["feature_names"])

    hourly = resample_to_hourly(
        docs,
        lab_ffill_limit_hours=lab_ffill_hours,
        demographics=demographics,
        patient_id=patient_id,
    )
    X = _build_serving_matrix(hourly, feature_names)
    risks = _predict_proba(model, X)
    if not len(risks):
        raise ValueError("Resampling produced no hourly rows to score.")

    observed = int(X.iloc[-1].notna().sum())
    warnings: List[str] = []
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

    return ScoredHistory(hourly, X, risks, model, metadata, feature_names, warnings)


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

    try:
        scored = await asyncio.to_thread(
            _score_history, docs, demographics, patient_id, lab_ffill_hours
        )
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    except ImportError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model dependency missing: {exc}. "
                   f"Install with `pip install -r requirements.txt`.",
        ) from exc
    except (ValueError, KeyError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not score patient: {exc}",
        ) from exc

    hourly, X, risks = scored.hourly, scored.X, scored.risks
    feature_names, metadata = scored.feature_names, scored.metadata
    warnings = list(scored.warnings)

    latest_risk = float(risks[-1])
    observed = int(X.iloc[-1].notna().sum())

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

    sufficient = len(hourly) >= MIN_HISTORY_HOURS
    if sufficient:
        verdict = "ALERT" if latest_risk >= threshold else "OK"
    else:
        # Deliberately not ALERT/OK: too little history to stand behind either.
        verdict = "INSUFFICIENT"
        warnings.append(
            f"Needs at least {MIN_HISTORY_HOURS} h of history to triage; "
            f"this patient has {len(hourly)} h."
        )

    logger.info(
        "Scored %s: risk=%.4f (%s) over %d hours, %d/%d features observed.",
        patient_id, latest_risk, verdict, len(hourly), observed, len(feature_names),
    )

    return PredictResponse(
        patient_id=patient_id,
        risk=latest_risk,
        verdict=verdict,
        threshold=threshold,
        sufficient_history=sufficient,
        min_history_hours=MIN_HISTORY_HOURS,
        n_readings=len(docs),
        n_hours=len(hourly),
        latest_hour=int(hourly["hour"].iloc[-1]),
        latest_ts=latest_ts,
        model_name=str(metadata.get("model_name", type(scored.model).__name__)),
        prediction_horizon_hours=metadata.get("prediction_horizon_hours"),
        n_features=len(feature_names),
        features_observed=observed,
        trajectory=traj,
        top_features=_top_contributions(scored.model, X, feature_names),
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
# Ward dashboard                                                               #
# --------------------------------------------------------------------------- #
# One request returns the whole board. The shape is the contract the reference
# frontend already codes against (`shared/sepsis.ts`): camelCase keys, patients
# under `patients`, plus `source` and `fetchedAt`. Field names here are
# snake_case with serialisation aliases so the Python stays idiomatic while the
# wire format matches that contract byte for byte.
#
# Why one endpoint instead of the dashboard fanning out over
# /api/patients/{id}/predict: scoring re-runs the full resample + feature build
# per patient, so N+1 round trips means N+1 independent loading states, N+1
# chances to half-render, and a board that can show two patients scored seconds
# apart as if they were simultaneous. One payload, one `fetchedAt`.
#
# Fields the contract defines but this ingestion feed has no source for --
# oxygen support, level of consciousness, urine output, capillary refill, blood
# culture status -- are returned as null and listed in `notMonitored`. They are
# never defaulted to a normal-looking value: NEWS2 scores "Alert" as zero
# points, so quietly assuming it would understate exactly the patients who are
# deteriorating.
_TREND_SOURCES: Tuple[Tuple[str, str, str], ...] = (
    ("heartRate", "HR", "BPM"),
    ("temperature", "Temp", "°C"),
    ("respiratoryRate", "Resp", "/ min"),
    ("spo2", "O2Sat", "%"),
    ("systolicBloodPressure", "SBP", "mmHg"),
    ("lactate", "Lactate", "mmol/L"),
)

#: Contract fields with no source in this feed. Surfaced so the UI can say
#: "not monitored" rather than showing an ambiguous dash.
NOT_MONITORED: Tuple[str, ...] = (
    "oxygenSupport", "mentalStatus", "urineOutputMlPerHour",
    "capillaryRefillSeconds", "bloodCultureStatus",
)

TREND_WINDOW_HOURS: int = int(os.getenv("TREND_WINDOW_HOURS", "24"))
# Presentation-only split of the alert band; see clinical.risk_band.
CRITICAL_RISK: float = float(os.getenv("CRITICAL_RISK", "0.60"))


class _Camel(BaseModel):
    """Base for the wire models: build in snake_case, serialise in camelCase."""

    model_config = ConfigDict(populate_by_name=True)


class VitalSnapshot(_Camel):
    heart_rate: Optional[float] = Field(None, serialization_alias="heartRate")
    temperature: Optional[float] = None
    blood_pressure: Optional[str] = Field(None, serialization_alias="bloodPressure")
    systolic_blood_pressure: Optional[float] = Field(
        None, serialization_alias="systolicBloodPressure"
    )
    mean_arterial_pressure: Optional[float] = Field(
        None, serialization_alias="meanArterialPressure"
    )
    respiratory_rate: Optional[float] = Field(None, serialization_alias="respiratoryRate")
    spo2: Optional[float] = None
    glucose: Optional[float] = None
    # Present in the contract, absent from this feed -- always null, never guessed.
    oxygen_support: Optional[str] = Field(None, serialization_alias="oxygenSupport")
    mental_status: Optional[str] = Field(None, serialization_alias="mentalStatus")
    urine_output_ml_per_hour: Optional[float] = Field(
        None, serialization_alias="urineOutputMlPerHour"
    )
    capillary_refill_seconds: Optional[float] = Field(
        None, serialization_alias="capillaryRefillSeconds"
    )


class OrganFunctionSnapshot(_Camel):
    lactate: Optional[float] = None
    creatinine: Optional[float] = None
    bilirubin: Optional[float] = None
    platelets: Optional[float] = None
    wbc: Optional[float] = None
    blood_culture_status: Optional[str] = Field(
        None, serialization_alias="bloodCultureStatus"
    )


class ClinicalScores(_Camel):
    news2: Optional[int] = None
    qsofa: Optional[int] = None
    sofa: Optional[int] = None
    # Additive: which components were unavailable, and out of what maximum.
    detail: Optional[Dict[str, Any]] = None


class RiskScore(_Camel):
    level: str = Field(..., description="Low, Moderate, High or Critical.")
    score: int = Field(..., ge=0, le=100, description="Model probability x 100.")
    probability: float = Field(..., description="The raw model output.")
    contributing_indicators: List[str] = Field(
        default_factory=list, serialization_alias="contributingIndicators"
    )
    scores: Optional[ClinicalScores] = None


class TrendSeries(_Camel):
    metric: str
    values: List[float] = Field(default_factory=list)
    unit: str
    window_hours: int = Field(..., serialization_alias="windowHours")


class AlertItem(_Camel):
    id: str
    title: str
    description: str
    created_at: str = Field(..., serialization_alias="createdAt")
    acknowledged: bool = False
    severity: str = "attention"


class TimelineEvent(_Camel):
    id: str
    label: str
    timestamp: str
    detail: Optional[str] = None


class LabResult(_Camel):
    name: str
    value: Any
    unit: str
    collected_at: str = Field(..., serialization_alias="collectedAt")
    status: str = Field(..., description="normal, attention or critical.")


class FeatureDriver(_Camel):
    label: str
    feature: str
    contribution: float
    value: Optional[float] = None


class DashboardPatient(_Camel):
    id: str
    name: str
    age: Optional[float] = None
    bed: str
    status: str
    updated: str
    vitals: VitalSnapshot
    organ_function: Optional[OrganFunctionSnapshot] = Field(
        None, serialization_alias="organFunction"
    )
    risk: RiskScore
    trends: List[TrendSeries] = Field(default_factory=list)
    alerts: List[AlertItem] = Field(default_factory=list)
    timeline: List[TimelineEvent] = Field(default_factory=list)
    labs: List[LabResult] = Field(default_factory=list)

    # --- additive: everything the reference contract has no slot for --------- #
    verdict: str = Field(..., description="ALERT, OK, INSUFFICIENT or ERROR.")
    sufficient_history: bool = Field(..., serialization_alias="sufficientHistory")
    hours_on_grid: int = Field(0, serialization_alias="hoursOnGrid")
    readings: int = 0
    features_observed: int = Field(0, serialization_alias="featuresObserved")
    n_features: int = Field(0, serialization_alias="nFeatures")
    risk_trajectory: List[Dict[str, Any]] = Field(
        default_factory=list, serialization_alias="riskTrajectory",
        description="Per-hour risk. The crossing hour is the product; keep it.",
    )
    crossed_at_hour: Optional[int] = Field(None, serialization_alias="crossedAtHour")
    lead_time_hours: Optional[int] = Field(
        None, serialization_alias="leadTimeHours",
        description="Hours elapsed since risk first crossed the threshold.",
    )
    top_features: List[FeatureDriver] = Field(
        default_factory=list, serialization_alias="topFeatures"
    )
    not_monitored: List[str] = Field(
        default_factory=list, serialization_alias="notMonitored"
    )
    warnings: List[str] = Field(default_factory=list)
    error: Optional[str] = None


class DashboardResponse(_Camel):
    patients: List[DashboardPatient] = Field(default_factory=list)
    source: str = "backend"
    fetched_at: datetime = Field(..., serialization_alias="fetchedAt")
    threshold: float
    critical_risk: float = Field(..., serialization_alias="criticalRisk")
    min_history_hours: int = Field(..., serialization_alias="minHistoryHours")
    model_name: Optional[str] = Field(None, serialization_alias="modelName")
    prediction_horizon_hours: Optional[int] = Field(
        None, serialization_alias="predictionHorizonHours"
    )
    notice: str = (
        "Risk scores come from a model trained on synthetic data and this is "
        "not a medical device. Do not use for clinical decisions."
    )

    model_config = ConfigDict(populate_by_name=True, protected_namespaces=())


def _f(row: "pd.Series", col: str, decimals: int = 1) -> Optional[float]:
    """One value off a resampled row as a rounded float, or None if absent."""
    if col not in row.index:
        return None
    value = row[col]
    if value is None or pd.isna(value):
        return None
    return round(float(value), decimals)


def _relative(ts: Optional[datetime], now: datetime) -> str:
    """'just now' / '4 min ago' / '3 h ago' -- what the reference UI shows."""
    if ts is None:
        return "unknown"
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    seconds = (now - ts).total_seconds()
    if seconds < 90:
        return "just now"
    if seconds < 3600:
        return f"{int(seconds // 60)} min ago"
    if seconds < 86400:
        return f"{int(seconds // 3600)} h ago"
    return f"{int(seconds // 86400)} d ago"


def _clock(ts: Optional[datetime]) -> str:
    return "--:--" if ts is None else ts.strftime("%H:%M")


def _build_patient(
    patient_id: str,
    docs: List[Dict[str, Any]],
    attrs: Dict[str, Any],
    scored: ScoredHistory,
    threshold: float,
    now: datetime,
) -> DashboardPatient:
    """Map one scored history onto the dashboard contract."""
    hourly, X, risks = scored.hourly, scored.X, scored.risks
    latest = hourly.iloc[-1]
    latest_ts = (
        hourly[TS_FIELD].iloc[-1].to_pydatetime() if TS_FIELD in hourly.columns else None
    )
    probability = float(risks[-1])
    sufficient = len(hourly) >= MIN_HISTORY_HOURS
    warnings = list(scored.warnings)

    if sufficient:
        verdict = "ALERT" if probability >= threshold else "OK"
        level = risk_band(probability, threshold, CRITICAL_RISK)
    else:
        verdict = "INSUFFICIENT"
        # No band at all: colouring a 1-hour patient "Critical" off an almost
        # empty feature row is the exact false confidence the guard exists for.
        level = "Unknown"
        warnings.append(
            f"Needs at least {MIN_HISTORY_HOURS} h of history to triage; "
            f"this patient has {len(hourly)} h."
        )

    sbp, dbp = _f(latest, "SBP", 0), _f(latest, "DBP", 0)
    vitals = VitalSnapshot(
        heart_rate=_f(latest, "HR", 0),
        temperature=_f(latest, "Temp", 1),
        blood_pressure=None if sbp is None or dbp is None else f"{sbp:.0f}/{dbp:.0f}",
        systolic_blood_pressure=sbp,
        mean_arterial_pressure=_f(latest, "MAP", 0),
        respiratory_rate=_f(latest, "Resp", 0),
        spo2=_f(latest, "O2Sat", 0),
        glucose=_f(latest, "Glucose", 0),
    )
    organ = OrganFunctionSnapshot(
        lactate=_f(latest, "Lactate", 1),
        creatinine=_f(latest, "Creatinine", 2),
        bilirubin=_f(latest, "Bilirubin_total", 2),
        platelets=_f(latest, "Platelets", 0),
        wbc=_f(latest, "WBC", 1),
    )

    # Bedside scores. Consciousness and oxygen support are not in this feed, so
    # both are passed as None and come back flagged partial.
    n2 = news2(
        respiratory_rate=vitals.respiratory_rate,
        spo2=vitals.spo2,
        systolic_bp=vitals.systolic_blood_pressure,
        heart_rate=vitals.heart_rate,
        temperature=vitals.temperature,
    )
    qs = qsofa(
        respiratory_rate=vitals.respiratory_rate,
        systolic_bp=vitals.systolic_blood_pressure,
    )

    drivers: List[FeatureDriver] = []
    for contribution in _top_contributions(scored.model, X, scored.feature_names, k=8):
        drivers.append(
            FeatureDriver(
                label=humanise_feature(contribution.feature),
                feature=contribution.feature,
                contribution=contribution.contribution,
                value=contribution.value,
            )
        )
    # Only the features pushing risk *up* read as indicators of concern.
    indicators = [d.label for d in drivers if d.contribution > 0][:4]

    trends: List[TrendSeries] = []
    window = hourly.tail(TREND_WINDOW_HOURS)
    for metric, column, unit in _TREND_SOURCES:
        if column not in window.columns:
            continue
        series = window[column].dropna()
        if len(series) < 2:
            continue
        trends.append(
            TrendSeries(
                metric=metric,
                values=[round(float(v), 2) for v in series.tolist()],
                unit=unit,
                window_hours=int(min(TREND_WINDOW_HOURS, len(window))),
            )
        )

    labs: List[LabResult] = []
    for column, (label, unit, decimals) in LAB_DISPLAY.items():
        value = _f(latest, column, decimals)
        if value is None:
            continue
        labs.append(
            LabResult(
                name=label,
                value=int(value) if decimals == 0 else value,
                unit=unit,
                collected_at=_clock(latest_ts),
                status=lab_status(column, value),
            )
        )

    # Risk trajectory, and the hour it first crossed -- the lead time the
    # system claims to buy is measured from here, so it is computed from the
    # curve rather than asserted.
    trajectory: List[Dict[str, Any]] = []
    ts_series = hourly[TS_FIELD] if TS_FIELD in hourly.columns else None
    crossed_at: Optional[int] = None
    crossing_ts: Optional[datetime] = None
    for i, value in enumerate(risks):
        hour = int(hourly["hour"].iloc[i])
        row_ts = None if ts_series is None else ts_series.iloc[i].to_pydatetime()
        trajectory.append({
            "hour": hour,
            "ts": None if row_ts is None else row_ts.isoformat(),
            "risk": round(float(value), 4),
        })
        if crossed_at is None and float(value) >= threshold:
            crossed_at, crossing_ts = hour, row_ts
    latest_hour = int(hourly["hour"].iloc[-1])
    lead_time = None if crossed_at is None else max(0, latest_hour - crossed_at)
    if not sufficient:
        crossed_at, crossing_ts, lead_time = None, None, None

    alerts: List[AlertItem] = []
    if verdict == "ALERT" and crossed_at is not None:
        alerts.append(AlertItem(
            id=f"{patient_id}:crossing",
            title=f"Risk crossed the alert threshold at hour {crossed_at}",
            description=(
                f"Now {probability:.2f} against a threshold of {threshold:.2f}"
                + (f" -- {lead_time} h since crossing" if lead_time else "")
            ),
            created_at=_relative(latest_ts, now),
            severity="critical" if level == "Critical" else "attention",
        ))
    for lab in labs:
        if lab.status == "critical":
            alerts.append(AlertItem(
                id=f"{patient_id}:lab:{lab.name}",
                title=f"{lab.name} outside the critical range",
                description=f"{lab.value} {lab.unit} at {lab.collected_at}",
                created_at=_relative(latest_ts, now),
                severity="critical",
            ))
    for i, warning in enumerate(warnings):
        alerts.append(AlertItem(
            id=f"{patient_id}:dq:{i}",
            title="Data quality",
            description=warning,
            created_at=_relative(latest_ts, now),
            severity="info",
        ))

    first_ts = (
        hourly[TS_FIELD].iloc[0].to_pydatetime() if TS_FIELD in hourly.columns else None
    )
    timeline: List[TimelineEvent] = [TimelineEvent(
        id=f"{patient_id}:admit",
        label="Monitoring started",
        timestamp=_clock(first_ts),
        detail=f"{len(docs):,} readings over {len(hourly)} h on the hourly grid",
    )]
    if crossed_at is not None:
        timeline.append(TimelineEvent(
            id=f"{patient_id}:crossing",
            label=f"Risk crossed {threshold:.2f}",
            timestamp=_clock(crossing_ts),
            detail=f"Hour {crossed_at} -- {lead_time} h of lead time so far",
        ))
    timeline.append(TimelineEvent(
        id=f"{patient_id}:latest",
        label="Latest reading scored",
        timestamp=_clock(latest_ts),
        detail=f"Hour {latest_hour}, risk {probability:.2f}",
    ))

    status_label = {
        "Critical": "Escalate", "High": "Monitoring",
        "Moderate": "Monitoring", "Low": "Stable",
    }.get(level, "Awaiting data")

    return DashboardPatient(
        id=patient_id,
        name=str(attrs.get("display_name") or display_name(patient_id)),
        age=attrs.get("Age"),
        bed=str(attrs.get("bed") or "--"),
        status=status_label,
        updated=_relative(latest_ts, now),
        vitals=vitals,
        organ_function=organ,
        risk=RiskScore(
            level=level,
            score=risk_score_0_100(probability),
            probability=round(probability, 4),
            contributing_indicators=indicators,
            scores=ClinicalScores(
                news2=n2.total,
                qsofa=qs.total,
                detail={"news2": n2.as_dict(), "qsofa": qs.as_dict()},
            ),
        ),
        trends=trends,
        alerts=alerts,
        timeline=timeline,
        labs=labs,
        verdict=verdict,
        sufficient_history=sufficient,
        hours_on_grid=len(hourly),
        readings=len(docs),
        features_observed=int(X.iloc[-1].notna().sum()),
        n_features=len(scored.feature_names),
        risk_trajectory=trajectory,
        crossed_at_hour=crossed_at,
        lead_time_hours=lead_time,
        top_features=drivers,
        not_monitored=list(NOT_MONITORED),
        warnings=warnings,
    )


def _unscoreable(
    patient_id: str, attrs: Dict[str, Any], n_readings: int, reason: str
) -> DashboardPatient:
    """A placeholder row so one broken patient cannot blank the whole ward."""
    return DashboardPatient(
        id=patient_id,
        name=str(attrs.get("display_name") or display_name(patient_id)),
        age=attrs.get("Age"),
        bed=str(attrs.get("bed") or "--"),
        status="Not scored",
        updated="unknown",
        vitals=VitalSnapshot(),
        risk=RiskScore(level="Unknown", score=0, probability=0.0),
        verdict="ERROR",
        sufficient_history=False,
        readings=n_readings,
        not_monitored=list(NOT_MONITORED),
        warnings=[reason],
        error=reason,
    )


@app.get("/api/dashboard", response_model=DashboardResponse)
async def dashboard(
    threshold: float = Query(ALERT_THRESHOLD, ge=0.0, le=1.0),
    lab_ffill_hours: int = Query(LAB_FFILL_HOURS, ge=0, le=168),
    patient_id: Optional[str] = Query(
        None, description="Score a single patient instead of the whole ward."
    ),
) -> DashboardResponse:
    """The whole ward, scored, in one payload.

    Reads are issued concurrently, then all the scoring runs inside a single
    worker thread: LightGBM inference is CPU-bound, so doing it inline would
    stall every other request on the event loop, and doing it in parallel
    threads would put concurrent callers on one booster for no real gain at
    ward scale.

    A patient who cannot be scored comes back with ``verdict: "ERROR"`` and an
    ``error`` string rather than taking the response down with them -- one
    patient with a corrupt reading should not blank the board.
    """
    db = get_db()
    now = datetime.now(timezone.utc)

    ids = [patient_id] if patient_id else await list_patients()
    if not ids:
        return DashboardResponse(
            patients=[], source="backend", fetched_at=now, threshold=threshold,
            critical_risk=CRITICAL_RISK, min_history_hours=MIN_HISTORY_HOURS,
        )

    readings, attributes = await asyncio.gather(
        asyncio.gather(*(_fetch_readings(db, pid) for pid in ids)),
        asyncio.gather(*(_fetch_patient_doc(db, pid) for pid in ids)),
    )

    def score_all() -> List[DashboardPatient]:
        out: List[DashboardPatient] = []
        for pid, docs, attrs in zip(ids, readings, attributes):
            if not docs:
                out.append(_unscoreable(pid, attrs, 0, "No readings ingested yet."))
                continue
            demographics = {k: v for k, v in attrs.items() if k in DEMOGRAPHIC_FIELDS}
            try:
                scored = _score_history(docs, demographics, pid, lab_ffill_hours)
                out.append(_build_patient(pid, docs, attrs, scored, threshold, now))
            except (FileNotFoundError, RuntimeError, ImportError) as exc:
                # Model-level failure: it will hit every patient, so say it once
                # per row but keep the shape the UI expects.
                out.append(_unscoreable(pid, attrs, len(docs), str(exc)))
            except Exception as exc:  # noqa: BLE001 - one bad row, not the ward
                logger.exception("Dashboard scoring failed for %s", pid)
                out.append(_unscoreable(pid, attrs, len(docs), f"{type(exc).__name__}: {exc}"))
        return out

    patients = await asyncio.to_thread(score_all)

    # Triage order, computed server-side so every client agrees: scored
    # patients by risk descending, then thin history, then failures.
    def rank(p: DashboardPatient) -> Tuple[int, float, str]:
        tier = 0 if p.verdict in {"ALERT", "OK"} else (1 if p.verdict == "INSUFFICIENT" else 2)
        return (tier, -p.risk.probability, p.id)

    patients.sort(key=rank)

    metadata: Dict[str, Any] = {}
    try:
        _, metadata = _load_model()
    except (FileNotFoundError, RuntimeError):
        pass

    logger.info(
        "Dashboard: %d patients (%d alerting) in one payload.",
        len(patients), sum(1 for p in patients if p.verdict == "ALERT"),
    )
    return DashboardResponse(
        patients=patients,
        source="backend",
        fetched_at=now,
        threshold=threshold,
        critical_risk=CRITICAL_RISK,
        min_history_hours=MIN_HISTORY_HOURS,
        model_name=metadata.get("model_name"),
        prediction_horizon_hours=metadata.get("prediction_horizon_hours"),
    )


# --------------------------------------------------------------------------- #
# Removal                                                                      #
# --------------------------------------------------------------------------- #
@app.delete("/api/patients/{patient_id}", status_code=status.HTTP_200_OK)
async def delete_patient(
    patient_id: str = Path(..., min_length=1, max_length=64),
) -> Dict[str, Any]:
    """Discharge one patient: drop their readings and static attributes.

    The filter is on the metaField, which is the only shape of delete a MongoDB
    time-series collection accepts.
    """
    db = get_db()
    try:
        result = await db[READINGS_COLLECTION].delete_many(
            {f"{META_FIELD}.patient_id": patient_id}
        )
        await db[PATIENTS_COLLECTION].delete_one({"_id": patient_id})
    except PyMongoError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Failed to delete patient: {exc}",
        ) from exc

    if not result.deleted_count:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No readings for patient {patient_id!r}.",
        )
    logger.info("Deleted %d readings for patient %s.", result.deleted_count, patient_id)
    return {
        "status": "ok",
        "patient_id": patient_id,
        "readings_deleted": result.deleted_count,
    }


@app.delete("/api/patients", status_code=status.HTTP_200_OK)
async def clear_all_patients(
    confirm: bool = Query(
        False, description="Must be true. Guards against an accidental wipe."
    ),
) -> Dict[str, Any]:
    """Clear the whole board -- every patient, every reading.

    Drops and recreates the collections rather than issuing a bulk delete:
    dropping is unconditional and instant on a time-series collection, where
    unfiltered deletes are restricted.
    """
    if not confirm:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Refusing to clear the board without ?confirm=true.",
        )
    db = get_db()
    try:
        await db[READINGS_COLLECTION].drop()
        await db[PATIENTS_COLLECTION].drop()
        await _ensure_collections(db)
    except PyMongoError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Failed to clear collections: {exc}",
        ) from exc
    logger.info("Cleared all patients and readings.")
    return {"status": "ok", "cleared": True}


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
