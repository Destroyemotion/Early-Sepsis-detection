# Sepsis Watch — early-stage sepsis detection

An end-to-end system that predicts sepsis **before** it is diagnosed: a
leakage-safe ML pipeline, an ingestion API that reconciles irregular bedside
device feeds onto an hourly grid, and an ICU dashboard that shows current risk,
how it got there, and which signals are driving it.

```
Sepsis/
├── backend/            Python: ML pipeline + FastAPI serving layer
│   ├── main.py             CLI — generate / train / demo
│   ├── src/                config, data, features, train, evaluate
│   ├── api/                main.py (FastAPI + Motor), resampling.py
│   ├── tests/              leakage, feature and resampling tests
│   ├── configs/            default.yaml
│   ├── artifacts/          trained model, metrics, SHAP, threshold sweep
│   ├── data/               generated datasets
│   ├── requirements.txt        ML pipeline deps
│   ├── requirements-api.txt    serving deps
│   └── Dockerfile
├── frontend/           React (Vite) dashboard
│   └── src/                App.jsx, Trajectory.jsx, api.js, simulate.js
└── Makefile            every command below, as a target
```

## Quickstart

Three terminals. From the project root:

```
make mongo      # 1. MongoDB in Docker
make api        # 2. FastAPI on :8000
make web        # 3. React dashboard on :5173
```

Then open http://localhost:5173 and click **Admit septic case** in the left
rail. That synthesises a 26-hour ICU stay at real device cadences, ingests it,
and scores it — so you can see the whole path work without a live data feed.

First time only:

```
make install        # ML deps  (numpy, pandas, sklearn, xgboost, lightgbm, shap)
make install-api    # API deps (fastapi, uvicorn, motor, pydantic)
make install-web    # npm install in frontend/
```

Run `make` on its own to list every target.

### Without make

```
docker run -d -p 27017:27017 --name sepsis-mongo mongo:7

cd backend
python -m uvicorn api.main:app --reload --port 8000

cd frontend
npm install && npm run dev
```

Use `python -m uvicorn`, not bare `uvicorn` — the bare command resolves to the
system Python and fails with `ModuleNotFoundError: No module named 'motor'`
even with the virtualenv active.

## Train the model

```
make demo                       # generate synthetic data, train, evaluate, explain
make generate                   # synthetic dataset only
make train                      # train on backend/data/synthetic.csv
```

Or directly, with options:

```
cd backend
python main.py demo
python main.py generate --out data/synthetic.csv --n-patients 500
python main.py train --data data/synthetic.csv --horizon 6
python main.py train --data /path/to/physionet/*.psv
```

Everything lands in `backend/artifacts/`: the winning model as
`best_model_<name>.joblib` (with its exact feature list baked into the
metadata), `metrics_summary.json`, out-of-fold predictions, a threshold sweep
per model, and SHAP global importance plus a summary plot.

## How it works

**Leakage prevention is the design constraint, not a feature.** Every split is
at `patient_id` level via `StratifiedGroupKFold`, so no patient ever appears in
both train and validation. Every rolling window is trailing (`center=False`),
deltas and slopes use within-patient backward shifts, and forward-fill only
carries values forward — never back. The label is positive from
`onset − horizon` (default 6 h), so the model is scored on genuine early
warning rather than on recognising sepsis that has already declared itself.
`backend/tests/test_leakage.py` asserts these properties rather than trusting
them.

**Frequency reconciliation is the serving problem.** Bedside devices emit at
wildly different rates — vitals every 5 minutes, most labs every 4 hours,
bilirubin every 12 — while the model was trained on a strict hourly grid.
`api/resampling.py` resolves this: vitals are averaged within the hour, labs
take the last value in the hour and carry forward for up to 24 h, and the grid
is gapless so silent hours still produce a row. It runs to a fixed schema, so a
patient with no labs yet still yields the exact same feature vector width the
model was fit on — otherwise columns shift and predictions are quietly
meaningless. There is a test for that specific failure.

**Class imbalance** is handled with `scale_pos_weight = n_neg/n_pos`,
recomputed per fold. Missing values are left un-imputed on purpose: both
XGBoost and LightGBM route NaN natively, and imputing a lab that was never
drawn invents information.

**AUPRC, not accuracy,** is the selection metric — at ~5% prevalence, accuracy
is uninformative. The default alert threshold of 0.15 comes from the threshold
sweep in `artifacts/threshold_metrics_lightgbm.csv`, chosen where sensitivity
reaches 0.95: missing a septic patient costs far more than a false alarm.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/api/ingest` | One partial reading — any subset of vitals/labs, exact timestamp |
| `POST` | `/api/ingest/batch` | Bulk append, for replaying a stay |
| `PUT` | `/api/patients/{id}` | Static attributes (Age, Gender, HospAdmTime) |
| `GET` | `/api/patients` | Patient roster |
| `GET` | `/api/patients/{id}/readings` | Raw readings as ingested — the audit trail |
| `GET` | `/api/patients/{id}/hourly` | The reconciled hourly grid |
| `GET` | `/api/patients/{id}/predict` | Risk, ALERT/OK verdict, trajectory, top contributions |
| `GET` | `/api/model` | Model card — name, feature count, OOF metrics |
| `GET` | `/health` | Liveness + database reachability |

Interactive docs at http://127.0.0.1:8000/docs.

Readings are stored one document per event in a MongoDB **native time-series
collection** (`timeField=ts`, `metaField=meta`), with a fallback to a regular
indexed collection on MongoDB < 5.0. Appending to an array inside a per-patient
document was rejected: a 5-minute feed produces ~288 readings per signal per
day and would eventually hit the 16 MB document ceiling, rewriting the whole
document on every insert.

```
curl -X POST http://127.0.0.1:8000/api/ingest \
  -H 'Content-Type: application/json' \
  -d '{"patient_id":"p1","timestamp":"2026-08-22T10:05:00Z","HR":96,"SBP":104,"Lactate":2.4}'

curl http://127.0.0.1:8000/api/patients/p1/predict
```

### Configuration

All optional, read from the environment.

| Variable | Default | Meaning |
| --- | --- | --- |
| `MONGODB_URI` | `mongodb://localhost:27017` | Connection string |
| `MONGODB_DB` | `sepsis` | Database name |
| `USE_TIMESERIES` | `true` | Use a native time-series collection |
| `LAB_FFILL_HOURS` | `24` | How long a lab value stays valid |
| `MODEL_PATH` | `artifacts/best_model_lightgbm.joblib` | Trained model |
| `CONFIG_PATH` | `configs/default.yaml` | Feature config |
| `ALERT_THRESHOLD` | `0.15` | Risk at/above which the verdict is ALERT |
| `CORS_ORIGINS` | `*` | Comma-separated allowed origins |

## Dashboard

The left rail is the triage queue, ordered by risk descending. The main panel
answers three questions in order: how bad (verdict), since when (the risk
trajectory, with the alert threshold as a hairline and the crossing hour
marked), and on what evidence (signed per-feature contributions for the current
hour, then the latest hourly values).

The trajectory is the point of the whole project — what matters clinically is
not today's number but the hour the line crossed, because that is the lead time
the system buys the care team.

Contributions come from LightGBM's own `pred_contrib=True`, which yields exact
per-row SHAP values without the `shap` package at serving time. Bars right of
the axis raise risk, left of it lower it.

The dashboard calls same-origin `/api/...` paths and Vite proxies them to
:8000, so there is no CORS preflight in development. Point `VITE_API_TARGET` at
a different backend if needed.

## Tests

```
make test        # or: cd backend && python -m pytest -q
```

Coverage is deliberately concentrated on the properties that are expensive to
get wrong: no patient crosses a fold, no feature sees the future, rolling
windows match hand-computed values, the hourly grid stays gapless, forward-fill
expires exactly at the cutoff, and the feature vector width is invariant to
which signals happened to arrive.

## Known limitations

Read these before quoting any number.

**The reported metrics come from synthetic data.** The generator produces
patients that are more separable than real ones, so treat AUROC/AUPRC as
evidence that the pipeline is correct, not as clinical performance. Point
`python main.py train --data` at real PhysioNet `.psv` files for a defensible
number.

**Temperature is the biggest serving gap.** The model leans heavily on
`Temp`, `Temp_roll3_max` and `Temp_roll12_std` — together with `Hct`,
`Glucose` and `BUN` they account for roughly 28% of the top-20 SHAP mass. If
your ingestion feed does not send them, those features are permanently NaN and
live risk will read systematically low. Either add them to the feed, or retrain
with `features.dynamic_columns` restricted to what you actually collect so the
offline metrics reflect serving conditions honestly. `/api/predict` returns a
warning in its `warnings` array when temperature is never observed, and the
dashboard surfaces it.

**Not a medical device.** This is a research and engineering scaffold. It has
not been validated on real patients and must not be used for clinical
decisions.
