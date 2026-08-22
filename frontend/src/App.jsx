/**
 * Sepsis Watch - ICU early-warning dashboard.
 *
 * One job: show which patients are trending toward sepsis, and why, right now.
 *
 * Layout follows triage order. The left rail is the queue, sorted by risk
 * descending, so the patient who needs attention is always at the top. The
 * main panel answers three questions in order: how bad (verdict), since when
 * (trajectory), and on what evidence (contributions + latest vitals).
 */

import { useCallback, useEffect, useMemo, useState } from 'react'
import * as api from './api.js'
import { buildDemographics, buildStay, newPatientId } from './simulate.js'
import Trajectory from './Trajectory.jsx'

const REFRESH_MS = 15_000

/** Watch band sits between "quiet" and the firing threshold. */
const bandFor = (risk, threshold) => {
  if (risk == null) return 'none'
  if (risk >= threshold) return 'alert'
  if (risk >= threshold * 0.5) return 'watch'
  return 'ok'
}

const VITAL_ORDER = [
  ['HR', 'bpm'], ['SBP', 'mmHg'], ['DBP', 'mmHg'], ['MAP', 'mmHg'],
  ['Resp', '/min'], ['O2Sat', '%'], ['Temp', '°C'], ['ShockIndex', 'HR/SBP'],
  ['Lactate', 'mmol/L'], ['WBC', '10³/µL'], ['Creatinine', 'mg/dL'],
  ['Platelets', '10³/µL'], ['Bilirubin_total', 'mg/dL'],
]

const fmt = (v, dp = 1) =>
  v == null || Number.isNaN(v) ? null : Number(v).toFixed(dp)

export default function App() {
  const [status, setStatus] = useState(null)
  const [model, setModel] = useState(null)
  const [patients, setPatients] = useState([])
  const [scores, setScores] = useState({}) // patient_id -> prediction
  const [selected, setSelected] = useState(null)
  const [hourly, setHourly] = useState(null)
  const [busy, setBusy] = useState(false)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  const threshold = model?.default_threshold ?? 0.15
  const selectedScore = selected ? scores[selected] : null

  /** Refresh the roster and score every patient. */
  const refresh = useCallback(async () => {
    try {
      const [h, ids] = await Promise.all([
        api.health().catch(() => null),
        api.listPatients(),
      ])
      setStatus(h)
      setPatients(ids)
      setError(null)

      // Scored in parallel; one patient failing must not blank the board.
      const results = await Promise.all(
        ids.map((id) =>
          api
            .getPrediction(id)
            .then((p) => [id, p])
            .catch((e) => [id, { error: e.message }])
        )
      )
      setScores(Object.fromEntries(results))

      setSelected((cur) => {
        if (cur && ids.includes(cur)) return cur
        // Default to the highest-risk patient - the one a clinician wants first.
        const ranked = results
          .filter(([, p]) => typeof p?.risk === 'number')
          .sort((a, b) => b[1].risk - a[1].risk)
        return ranked[0]?.[0] ?? ids[0] ?? null
      })
    } catch (e) {
      setError(e.message)
      setStatus(null)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    api.modelInfo().then(setModel).catch(() => setModel(null))
    refresh()
    const t = setInterval(refresh, REFRESH_MS)
    return () => clearInterval(t)
  }, [refresh])

  // Latest hourly row for the vitals panel.
  useEffect(() => {
    if (!selected) return setHourly(null)
    let live = true
    api
      .getHourly(selected)
      .then((h) => live && setHourly(h))
      .catch(() => live && setHourly(null))
    return () => {
      live = false
    }
  }, [selected, scores[selected]?.n_hours])

  /** Synthesise one ICU stay and ingest it, so the board is never empty. */
  const simulate = async (deteriorating) => {
    setBusy(true)
    setError(null)
    try {
      const id = newPatientId()
      const readings = buildStay({ patientId: id, hours: 26, deteriorating, onsetHour: 15 })
      // Demographics first: they are merged in at resample time.
      await api.upsertPatient(id, buildDemographics())
      // Chunked so a long stay doesn't exceed the request body limit.
      for (let i = 0; i < readings.length; i += 400) {
        await api.ingestBatch(readings.slice(i, i + 400))
      }
      await refresh()
      setSelected(id)
    } catch (e) {
      setError(`Could not create the simulated patient: ${e.message}`)
    } finally {
      setBusy(false)
    }
  }

  const ranked = useMemo(() => {
    return [...patients].sort((a, b) => {
      const ra = scores[a]?.risk
      const rb = scores[b]?.risk
      if (ra == null && rb == null) return a.localeCompare(b)
      if (ra == null) return 1
      if (rb == null) return -1
      return rb - ra
    })
  }, [patients, scores])

  const alertCount = ranked.filter(
    (id) => typeof scores[id]?.risk === 'number' && scores[id].risk >= threshold
  ).length

  const dbUp = status?.mongodb === true

  return (
    <div className="app">
      <header className="statusrail">
        <div className="brand">
          <b>SEPSIS</b>
          <span>WATCH</span>
        </div>

        <span className="chip">
          <i className={`dot ${dbUp ? 'live' : 'down'}`} />
          {dbUp ? 'ingest live' : 'backend unreachable'}
        </span>

        <span className="spacer" />

        {alertCount > 0 && (
          <span className="chip" style={{ color: 'var(--alert)' }}>
            {alertCount} of {ranked.length} above threshold
          </span>
        )}
        {model && (
          <span className="chip">
            {model.model_name} · {model.n_features} features
            {model.prediction_horizon_hours
              ? ` · ${model.prediction_horizon_hours}h lead`
              : ''}
          </span>
        )}
      </header>

      <div className="body">
        <aside className="rail">
          <div className="rail-head">
            <span className="eyebrow">Patients · by risk</span>
            <button className="btn ghost" onClick={refresh} disabled={busy}>
              refresh
            </button>
          </div>

          <div className="rail-list">
            {loading && (
              <div style={{ display: 'grid', gap: 10, padding: '8px 10px' }}>
                <div className="skel" />
                <div className="skel" style={{ width: '70%' }} />
                <div className="skel" style={{ width: '85%' }} />
              </div>
            )}

            {!loading && ranked.length === 0 && (
              <p style={{ padding: '4px 10px', color: 'var(--faint)', fontSize: 12 }}>
                No patients yet. Admit a simulated one below.
              </p>
            )}

            {ranked.map((id) => {
              const s = scores[id]
              const band = bandFor(s?.risk, threshold)
              return (
                <button
                  key={id}
                  className={`pcard s-${band}`}
                  aria-current={id === selected}
                  onClick={() => setSelected(id)}
                >
                  <span>
                    <span className="pid">{id}</span>
                    <br />
                    <span className="psub">
                      {s?.error
                        ? 'not scored'
                        : `${s?.n_hours ?? '–'}h · ${s?.n_readings ?? '–'} readings`}
                    </span>
                  </span>
                  <span className="prisk">
                    {s?.risk == null ? '––' : s.risk.toFixed(2)}
                  </span>
                </button>
              )
            })}
          </div>

          <div className="rail-foot" style={{ display: 'grid', gap: 6 }}>
            <button className="btn" onClick={() => simulate(true)} disabled={busy}>
              {busy ? 'admitting…' : 'Admit septic case'}
            </button>
            <button className="btn" onClick={() => simulate(false)} disabled={busy}>
              Admit stable case
            </button>
          </div>
        </aside>

        <main className="main">
          {error && (
            <div className="section">
              <div className="notice bad">
                <span>
                  {error}
                  {!dbUp && (
                    <>
                      {' '}Start the API with <code>make mongo &amp;&amp; make api</code>, or{' '}
                      <code>cd backend &amp;&amp; python -m uvicorn api.main:app --reload --port 8000</code>.
                    </>
                  )}
                </span>
              </div>
            </div>
          )}

          {!selected && !loading && !error && (
            <div className="empty">
              <h2>No patient selected</h2>
              <p>
                Admit a simulated case from the left rail to see ingestion,
                hourly resampling and scoring run end to end. The septic case
                deteriorates from hour 15.
              </p>
            </div>
          )}

          {selectedScore?.error && (
            <div className="section">
              <div className="notice bad">
                <span>Could not score {selected}: {selectedScore.error}</span>
              </div>
            </div>
          )}

          {selectedScore && !selectedScore.error && (
            <>
              <Verdict s={selectedScore} threshold={threshold} />

              <section className="section">
                <span className="eyebrow">Risk trajectory · hourly, backward-looking only</span>
                <Trajectory points={selectedScore.trajectory} threshold={threshold} />
              </section>

              {selectedScore.warnings?.length > 0 && (
                <section className="section">
                  <span className="eyebrow">Data quality</span>
                  {selectedScore.warnings.map((w, i) => (
                    <div className="notice" key={i}>
                      <span>{w}</span>
                    </div>
                  ))}
                </section>
              )}

              <Why features={selectedScore.top_features} />

              <Vitals hourly={hourly} />
            </>
          )}
        </main>
      </div>
    </div>
  )
}

/* ------------------------------------------------------------------------- */

function Verdict({ s, threshold }) {
  const band = bandFor(s.risk, threshold)
  const label = band === 'alert' ? 'ALERT' : band === 'watch' ? 'WATCH' : 'STABLE'
  const when = s.latest_ts ? new Date(s.latest_ts) : null

  return (
    <section className={`section v-${band}`}>
      <div className="verdict">
        <div className="who">
          <span className="eyebrow">Patient</span>
          <h1>{s.patient_id}</h1>
          <p>
            Scored at hour h+{s.latest_hour}
            {when ? ` · ${when.toLocaleString()}` : ''}
          </p>
        </div>

        <div>
          <span className="eyebrow">Sepsis risk</span>
          <div className="bigrisk">
            {s.risk.toFixed(2)}
            <small> /1.00</small>
          </div>
        </div>

        <div style={{ paddingBottom: 6 }}>
          <span className="badge">
            <i className="dot" style={{ background: 'currentColor' }} />
            {label}
          </span>
        </div>
      </div>

      <div className="meta">
        <div>
          <span className="eyebrow">Threshold</span>
          <span className="v">{s.threshold.toFixed(2)}</span>
        </div>
        <div>
          <span className="eyebrow">History</span>
          <span className="v">{s.n_hours} h</span>
        </div>
        <div>
          <span className="eyebrow">Readings</span>
          <span className="v">{s.n_readings.toLocaleString()}</span>
        </div>
        <div>
          <span className="eyebrow">Features observed</span>
          <span className="v">
            {s.features_observed}/{s.n_features}
          </span>
        </div>
        <div>
          <span className="eyebrow">Model</span>
          <span className="v">{s.model_name}</span>
        </div>
        {s.prediction_horizon_hours != null && (
          <div>
            <span className="eyebrow">Trained lead</span>
            <span className="v">{s.prediction_horizon_hours} h</span>
          </div>
        )}
      </div>
    </section>
  )
}

function Why({ features }) {
  if (!features?.length) return null
  const max = Math.max(...features.map((f) => Math.abs(f.contribution))) || 1

  return (
    <section className="section">
      <span className="eyebrow">
        Why · signed contribution to this hour's score
      </span>
      <div className="why">
        {features.map((f) => {
          const pct = (Math.abs(f.contribution) / max) * 50
          const up = f.contribution >= 0
          return (
            <div className="wrow" key={f.feature}>
              <span className="wname" title={f.feature}>
                {f.feature}
              </span>
              <span className="wbar">
                <i className={up ? 'up' : 'down'} style={{ width: `${pct}%` }} />
              </span>
              <span className="wval">
                {f.value == null ? 'no data' : fmt(f.value, 2)}
              </span>
            </div>
          )
        })}
      </div>
      <p style={{ color: 'var(--faint)', fontSize: 11.5, marginTop: 12, marginBottom: 0 }}>
        Bars right of the axis raise risk, left of it lower it. Length is the
        size of the push on the log-odds; the right-hand column is the feature's
        current value.
      </p>
    </section>
  )
}

function Vitals({ hourly }) {
  const row = hourly?.rows?.length ? hourly.rows[hourly.rows.length - 1] : null
  if (!row) return null

  return (
    <section className="section" style={{ borderBottom: 'none' }}>
      <span className="eyebrow">Latest hourly values · h+{row.hour}</span>
      <div className="grid">
        {VITAL_ORDER.filter(([k]) => k in row).map(([k, unit]) => {
          const v = row[k]
          const missing = v == null
          return (
            <div className={`cell${missing ? ' stale' : ''}`} key={k}>
              <span className="eyebrow">
                {k} <span style={{ color: 'var(--faint)' }}>{unit}</span>
              </span>
              <div className="cv">{missing ? '' : fmt(v, 2)}</div>
            </div>
          )
        })}
      </div>
      <p style={{ color: 'var(--faint)', fontSize: 11.5, marginTop: 12, marginBottom: 0 }}>
        Vitals are hourly means, labs are the last value in the hour carried
        forward for up to 24 h. A dash means never observed.
      </p>
    </section>
  )
}
