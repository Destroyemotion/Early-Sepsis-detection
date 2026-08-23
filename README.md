# Sepsis Watch — early-stage sepsis detection

An end-to-end system that predicts sepsis **before** it is diagnosed: a
leakage-safe ML pipeline, an ingestion API that reconciles irregular bedside
device feeds onto an hourly grid, and an ICU dashboard that shows current risk,
how it got there, and which signals are driving it.

```
Sepsis/
├── backend/            Python: ML pipeline + FastAPI serving layer
│   ├── main.py             CLI — generate / train / demo
│   ├── seed.py             fill a running API with a synthetic ward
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
│   └── src/                App.jsx, Trajectory.jsx, api.js,
│                           triage.js (+ tests), simulate.js
└── Makefile            every command below, as a target
```

## Quickstart

Three terminals. From the project root:

```
make mongo      # 1. MongoDB in Docker
make api        # 2. FastAPI on :8000
make web        # 3. React dashboard on :5173
```

Then fill the board with a synthetic ward and open http://localhost:5173:

```
make seed
```

That creates seven patients covering every state the dashboard can show: two
clear septic cases with different onset hours (so the crossing marker and the
lead time differ between them), one shallow drift that sits in WATCH without
firing, two stable patients, one admitted an hour ago that trips the history
guard, and one whose monitor sends no temperature, which raises the
data-quality warning. `make reseed` clears the board first — useful between
demo runs. The cohort is deterministic (`--seed`, default 7), so a rehearsed
demo shows the same board twice.

For a single patient instead, click **Admit septic case** in the left rail: it
synthesises a 26-hour ICU stay at real device cadences, ingests it, and scores
it — the whole path, without a live data feed.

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

## Workflow

Source: [`workflow.mermaid`](workflow.mermaid) — edit that file, then paste
it into <https://mermaid.live> to export a PNG or SVG for slides.

```mermaid
flowchart TD

%% ===========================================================================
%% 1. OFFLINE: build the model
%% ===========================================================================
subgraph TRAIN["① Offline · train the model"]
  direction TB
  RAW["Training data<br/><i>PhysioNet 2019 .psv<br/>or synthetic generator</i>"]
  LOAD["Load to one row<br/>per patient-hour<br/><i>ICULOS = hour + 1</i>"]
  LABEL["Shift the label backwards<br/>by the prediction horizon<br/><b>positive from onset − 6 h</b>"]
  FEATA["Build feature matrix<br/><b>239 columns</b><br/><i>trailing rolling 3/6/12 h,<br/>deltas, slopes, domain scores</i>"]
  CV["StratifiedGroupKFold<br/><b>split on patient_id</b>"]
  FIT["Fit XGBoost + LightGBM<br/><i>scale_pos_weight per fold,<br/>NaN left un-imputed</i>"]
  EVAL["Out-of-fold AUPRC / AUROC<br/>+ threshold sweep<br/><i>pick 0.95 sensitivity → 0.15</i>"]

  RAW --> LOAD --> LABEL --> FEATA --> CV --> FIT --> EVAL
end

EVAL ==> ART[["<b>artifacts/</b><br/>best_model_lightgbm.joblib<br/>feature_names · metrics · SHAP"]]

%% ===========================================================================
%% 2. LIVE INGESTION
%% ===========================================================================
subgraph INGEST["② Live · ingest an irregular device feed"]
  direction TB
  DEV["Bedside devices<br/><i>vitals every 5 min<br/>shock index every 10 min<br/>labs every 4 h · bilirubin 12 h</i>"]
  POST["POST /api/ingest<br/>POST /api/ingest/batch<br/><i>any subset of fields,<br/>extra=forbid rejects typos</i>"]
  VALID{"Passes physiological<br/>bounds?"}
  R422["422 with the offending field<br/><i>nothing partially written</i>"]
  MONGO[("MongoDB<br/><b>native time-series</b><br/>timeField=ts · metaField=meta<br/><i>one doc per event</i>")]
  ATTRS["PUT /api/patients/id<br/><i>Age · Gender · HospAdmTime</i>"]

  DEV --> POST --> VALID
  VALID -- no --> R422
  VALID -- yes --> MONGO
  ATTRS --> MONGO
end

%% ===========================================================================
%% 3. SCORING
%% ===========================================================================
subgraph SCORE["③ Score · GET /api/patients/id/predict"]
  direction TB
  FETCH["Fetch this patient's readings"]
  RESAMPLE["<b>Reconcile frequencies</b><br/>resample to a strict gapless<br/>hourly grid<br/><i>vitals = hourly mean,<br/>labs = last value in hour</i>"]
  FFILL["Forward-fill labs<br/><b>24 h staleness cutoff</b><br/><i>never backwards</i>"]
  ENSURE["Materialise every expected signal,<br/>all-NaN if never observed<br/><i>keeps the vector width fixed</i>"]
  FEATB["Build feature matrix<br/><b>same code as training</b>"]
  ALIGN["reindex to metadata<br/>feature_names<br/><b>239 columns, exact order</b>"]
  PRED["LightGBM predict_proba<br/>every hour → trajectory"]
  SHAP["pred_contrib=True<br/><i>exact per-row SHAP,<br/>no shap package at serving</i>"]

  FETCH --> RESAMPLE --> FFILL --> ENSURE --> FEATB --> ALIGN --> PRED --> SHAP
end

MONGO ==> FETCH
ART ==> ALIGN

%% ===========================================================================
%% 4. VERDICT
%% ===========================================================================
SHAP --> HIST{"At least<br/>MIN_HISTORY_HOURS<br/>on the grid?"}
HIST -- "no · 1–2 h" --> INSUF["<b>INSUFFICIENT</b><br/><i>rolling windows still empty —<br/>UI shows an em dash, hides the<br/>trajectory and the bars</i>"]
HIST -- yes --> THRESH{"risk ≥ threshold<br/><i>0.15</i>?"}
THRESH -- yes --> ALERTV["<b>ALERT</b><br/><i>≈6 h before onset</i>"]
THRESH -- no --> OKV["<b>OK</b><br/><i>watch band at ≥ half threshold</i>"]

%% ===========================================================================
%% 5. DASHBOARD
%% ===========================================================================
subgraph UI["④ Dashboard · localhost:5173"]
  direction TB
  RAIL["<b>Triage rail</b><br/>scored by risk desc →<br/>thin history → failed"]
  VERDICT["<b>How bad</b><br/>risk · verdict · features observed"]
  TRAJ["<b>Since when</b><br/>strip-chart with the threshold<br/>as a hairline and the<br/><b>crossing hour marked</b>"]
  WHY["<b>On what evidence</b><br/>signed SHAP bars<br/>+ latest hourly values"]
  WARN["<b>Data quality</b><br/><i>e.g. Temp never observed →<br/>risk reads systematically low</i>"]

  RAIL --> VERDICT --> TRAJ --> WHY --> WARN
end

INSUF --> RAIL
ALERTV --> RAIL
OKV --> RAIL

SEED["<b>make seed</b><br/><i>7-patient synthetic ward:<br/>2 septic · 1 watch · 2 stable ·<br/>1 too-new · 1 missing Temp</i>"]
SEED -.-> POST

%% ===========================================================================
classDef data fill:#eef4fb,stroke:#5b7fa6,color:#16222e
classDef proc fill:#ffffff,stroke:#8b98a5,color:#16222e
classDef guard fill:#fff8e6,stroke:#c98a00,color:#3d2c00
classDef bad fill:#ffecee,stroke:#c9313f,color:#3d0006
classDef good fill:#e9f9f3,stroke:#1d9c74,color:#00291d
classDef store fill:#f3eefb,stroke:#7d5ba6,color:#1d1029
classDef demo fill:#f6f7f8,stroke:#b6bec7,color:#3d474f

class RAW,LOAD,DEV,ATTRS data
class LABEL,FEATA,CV,FIT,EVAL,FETCH,RESAMPLE,FFILL,ENSURE,FEATB,ALIGN,PRED,SHAP,POST proc
class VALID,HIST,THRESH guard
class R422,INSUF,ALERTV,WARN bad
class OKV good
class MONGO,ART store
class RAIL,VERDICT,TRAJ,WHY demo
class SEED demo
```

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
| `PUT` | `/api/patients/{id}` | Static attributes (Age, Gender, HospAdmTime) + optional `display_name`/`bed` labels |
| `GET` | `/api/patients` | Patient roster |
| `GET` | `/api/patients/{id}/readings` | Raw readings as ingested — the audit trail |
| `GET` | `/api/patients/{id}/hourly` | The reconciled hourly grid |
| `GET` | `/api/patients/{id}/predict` | Risk, ALERT/OK/INSUFFICIENT verdict, trajectory, top contributions |
| `GET` | `/api/dashboard` | The **whole ward, scored, in one call** — every patient's vitals, NEWS2/qSOFA, risk trajectory, labs, alerts and timeline |
| `GET` | `/api/model` | Model card — name, feature count, OOF metrics |
| `DELETE` | `/api/patients/{id}` | Discharge one patient: their readings and attributes |
| `DELETE` | `/api/patients?confirm=true` | Clear the whole board — unrecoverable |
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

curl -X DELETE 'http://127.0.0.1:8000/api/patients?confirm=true'
```

The wipe requires `confirm=true` because it drops the collections rather than
filtering them: unfiltered deletes are restricted on a MongoDB time-series
collection, so there is nothing to roll back.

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
| `CRITICAL_RISK` | `0.60` | Risk at/above which `/api/dashboard` bands a patient Critical |
| `MIN_HISTORY_HOURS` | `3` | Below this the verdict is INSUFFICIENT and no risk is shown |
| `TREND_WINDOW_HOURS` | `24` | How many trailing hours `/api/dashboard` returns per trend series |
| `CORS_ORIGINS` | `*` | Comma-separated allowed origins |

### Why risk is withheld on short stays

A patient with one hour on the grid still produces a probability, and that
probability renders exactly as confidently as one backed by a full day — but
every 3-, 6- and 12-hour rolling feature behind it is empty, so it carries
almost no information. Rather than print it, `/api/predict` returns
`verdict: "INSUFFICIENT"` with `sufficient_history: false` below
`MIN_HISTORY_HOURS`, and the dashboard shows an em dash, suppresses the
trajectory and the contribution bars, and sorts the patient below every scored
one. The number is still in the `risk` field for anything that wants it.

## Dashboard

The left rail is the triage queue: scored patients by risk descending, then
patients whose stay is too short to score, then anything that failed. The main
panel answers three questions in order: how bad (verdict), since when (the risk
trajectory, with the alert threshold as a hairline and the crossing hour
marked), and on what evidence (signed per-feature contributions for the current
hour, then the latest hourly values).

The trajectory is the point of the whole project — what matters clinically is
not today's number but the hour the line crossed, because that is the lead time
the system buys the care team.

Contributions come from LightGBM's own `pred_contrib=True`, which yields exact
per-row SHAP values without the `shap` package at serving time. Bars right of
the axis raise risk, left of it lower it.

Each row has a discharge control on hover, and **Clear board** wipes everything
— useful between demo runs, since a board still holding the previous run's
patients buries the one you want to talk about.

The dashboard polls a single endpoint — `GET /api/dashboard` — every 15 s and
renders the whole ward from that one payload, rather than one request per
patient. That matters for more than round trips: every patient in the response
shares one `fetchedAt`, so the board can never show two patients scored seconds
apart as though they were simultaneous, and there is one loading state instead
of N. NEWS2 and qSOFA are computed server-side (SpO2 Scale 1; components that
this feed never carries — supplemental oxygen, consciousness — are reported
*unavailable*, never scored as normal), so the client never re-derives a
clinical number the server already decided.

The dashboard calls same-origin `/api/...` paths and Vite proxies them to
:8000, so there is no CORS preflight in development. Point `VITE_API_TARGET` at
a different backend if needed.

### Using the PulseGuard reference frontend

`/api/dashboard` implements the PulseGuard `SepsisDashboardResponse` contract
(`shared/sepsis.ts`) exactly: the required patient fields are emitted under the
same camelCase names, and the extra fields this backend adds (the risk
trajectory, lead time, per-feature drivers, `notMonitored`, verdict) are
additive and ignored by that client. So the reference app runs against this
backend with **one env var** — set `SEPSIS_API_BASE_URL` to the FastAPI origin
(e.g. `http://127.0.0.1:8000`) and it fetches the live ward instead of its demo
data. Its `SEPSIS_API_KEY` bearer token, if set, is attached server-side only
and is never exposed to the browser.

## Deploying the frontend to Vercel

The `frontend/` is a static Vite build and deploys to Vercel cleanly; the
backend (FastAPI + MongoDB + LightGBM) is a stateful service that does **not**
belong on Vercel's serverless runtime — run it from the `Dockerfile` on a
container host (Render, Railway, Fly.io, Cloud Run) or any VM, and point the
deployed frontend at it.

In development the client uses same-origin `/api` paths that Vite proxies to
:8000. A production build has no proxy, so set **`VITE_API_BASE_URL`** at build
time to the backend's public origin and every request goes straight there;
leaving it unset preserves the local dev behaviour. This is read in
`src/api.js`, and `frontend/vercel.json` pins the Vite framework and an SPA
fallback.

Fastest path is the Vercel CLI from inside `frontend/`:

```bash
cd frontend
npm i -g vercel
vercel                                   # first run links/creates the project
vercel env add VITE_API_BASE_URL         # paste the backend HTTPS origin
vercel --prod                            # deploy
```

Or import the repo in the Vercel dashboard, set **Root Directory** to
`frontend`, and add `VITE_API_BASE_URL` under Settings → Environment Variables.

Two things that will otherwise silently break the deploy: the backend origin
**must be HTTPS** (an HTTPS Vercel page cannot call an HTTP API — the browser
blocks it as mixed content; a tunnel like `cloudflared`/`ngrok` is the quick way
to get TLS in front of a local backend), and the backend must allow the Vercel
origin via CORS. The default `CORS_ORIGINS=*` works immediately; before a real
demo, set `CORS_ORIGINS=https://<your-app>.vercel.app` to lock it down.

## Tests

```
make test        # both suites
make test-api    # or: cd backend && python -m pytest -q
make test-web    # or: cd frontend && node --test src/*.test.mjs
```

Coverage is deliberately concentrated on the properties that are expensive to
get wrong: no patient crosses a fold, no feature sees the future, rolling
windows match hand-computed values, the hourly grid stays gapless, forward-fill
expires exactly at the cutoff, and the feature vector width is invariant to
which signals happened to arrive.

The frontend suite covers `src/triage.js` — the rules that decide which patient
a clinician sees first, including that a high score on thin history never
colours as an alert. It uses Node's built-in test runner, so it needs no
`node_modules` and runs before `npm install`.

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
