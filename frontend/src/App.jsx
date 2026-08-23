/**
 * Sepsis Watch -- Clinical Signal Room.
 *
 * One job: show which patients are trending toward sepsis, and why, right now.
 * The visual language mirrors the reference "PulseGuard" frontend; the data all
 * comes from a single poll of `GET /api/dashboard`, which returns the whole
 * ward already scored -- vitals, per-hour risk trajectory, NEWS2/qSOFA, labs,
 * alerts and timeline -- so the board never fans out into one request per
 * patient and never shows two patients scored at different instants together.
 *
 * Where the reference mocked data, this reads the real payload instead:
 *   - risk score is `risk.score`, not a constant keyed off the level
 *   - clinical indicators are the model's own top positive SHAP drivers
 *   - alerts are real events with stable ids, so acknowledgement survives a poll
 *   - the patient filter is a pure function of (patient, query), not a memo that
 *     went stale against the previous poll
 *   - the trajectory chart plots actual per-hour risk with the threshold
 *     crossing marked; the range tabs slice that real series
 *   - unmeasured fields (oxygen, mentation, urine output...) say "Not monitored"
 *     rather than borrowing a normal-looking default
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import * as api from './api.js'
import { buildDemographics, buildStay, newPatientId } from './simulate.js'
import { alertCount, compareByTriage, isTriageable, matchesQuery, toneFor } from './triage.js'
import Trajectory from './Trajectory.jsx'
import {
  Activity, AlertTriangle, Bell, Check, ChevronDown, Clock3, FileText, Info,
  LayoutDashboard, Menu, MoreHorizontal, Search, Settings, ShieldCheck,
  SlidersHorizontal, Trash, TrendingUp, Users, X, Zap,
} from './icons.jsx'

const REFRESH_MS = 15_000

const NAV = [
  ['Dashboard', LayoutDashboard],
  ['Patients', Users],
  ['Alerts', Bell],
  ['Monitoring', Activity],
  ['Analytics', SlidersHorizontal],
  ['Settings', Settings],
]

/** NEWS2 component key for each vital we print, so its dot reflects a real
 *  sub-score rather than an invented threshold. */
const VITAL_NEWS2_KEY = {
  heartRate: 'heartRate',
  temperature: 'temperature',
  systolicBloodPressure: 'systolicBloodPressure',
  respiratoryRate: 'respiratoryRate',
  spo2: 'spo2',
}

const num = (v) => (typeof v === 'number' && !Number.isNaN(v) ? v : null)
const dash = (v, unit) => (v == null || v === '' ? '—' : unit ? `${v} ${unit}` : `${v}`)
const initials = (name) =>
  String(name || '?')
    .split(/\s+/)
    .map((w) => w[0])
    .slice(0, 2)
    .join('')
    .toUpperCase()

/** 0 NEWS2 points -> ok, 1-2 -> warn, 3 -> crit, unmeasured -> none. */
function vitalTone(patient, key) {
  const news2Key = VITAL_NEWS2_KEY[key]
  const components = patient?.risk?.scores?.detail?.news2?.components
  if (!components || !(news2Key in components)) return 'none'
  const points = components[news2Key]
  if (points >= 3) return 'crit'
  if (points >= 1) return 'warn'
  return 'ok'
}

export default function App() {
  const [data, setData] = useState(null) // whole /api/dashboard payload
  const [selectedId, setSelectedId] = useState(null)
  const [active, setActive] = useState('Dashboard')
  const [query, setQuery] = useState('')
  const [menuOpen, setMenuOpen] = useState(false)
  const [acknowledged, setAcknowledged] = useState({}) // alert id -> true
  const [range, setRange] = useState(24) // trajectory window in hours
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const [toasts, setToasts] = useState([])
  const toastSeq = useRef(0)

  const patients = data?.patients ?? []
  const threshold = data?.threshold ?? 0.15
  const selected =
    patients.find((p) => p.id === selectedId) ?? patients[0] ?? null

  const pushToast = useCallback((title, description, tone = 'ok') => {
    const id = ++toastSeq.current
    setToasts((t) => [...t, { id, title, description, tone }])
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), 4200)
  }, [])

  /** One request scores the whole ward. */
  const refresh = useCallback(
    async ({ silent } = {}) => {
      if (silent) setRefreshing(true)
      try {
        const payload = await api.getDashboard()
        setData(payload)
        setError(null)
        setSelectedId((cur) => {
          if (cur && payload.patients.some((p) => p.id === cur)) return cur
          // Open on the patient who needs attention first, skipping any whose
          // score is disclaimed -- landing on a greyed-out card is a confusing
          // first screen.
          const ranked = [...payload.patients]
            .filter(isTriageable)
            .sort(compareByTriage)
          return ranked[0]?.id ?? payload.patients[0]?.id ?? null
        })
      } catch (e) {
        setError(e.message)
      } finally {
        setLoading(false)
        if (silent) setTimeout(() => setRefreshing(false), 420)
      }
    },
    []
  )

  useEffect(() => {
    refresh()
    const t = setInterval(() => refresh({ silent: true }), REFRESH_MS)
    return () => clearInterval(t)
  }, [refresh])

  /** Synthesise one ICU stay and ingest it, so the board is never empty. */
  const simulate = async (deteriorating) => {
    setBusy(true)
    setError(null)
    try {
      const id = newPatientId()
      // Randomise when deterioration starts (9h..19h into a 26h stay) so each
      // synthetic patient crosses the threshold at a different time and shows a
      // different lead time. buildStay separately draws a random severity
      // ceiling per patient, so their peak risk spreads across the range instead
      // of every deteriorating admission pegging at 1.00.
      const onsetHour = 9 + Math.round(Math.random() * 10)
      const readings = buildStay({ patientId: id, hours: 26, deteriorating, onsetHour })
      // A short, obviously-synthetic label and a plausible bed, both derived
      // from the generated id so repeated demos stay distinct on the board.
      const suffix = (id.split('-')[1] ?? '').slice(-2)
      await api.upsertPatient(id, {
        ...buildDemographics(),
        display_name: `${deteriorating ? 'Deteriorating' : 'Stable'} demo · ${suffix}`,
        bed: `ICU-${suffix}`,
      })
      for (let i = 0; i < readings.length; i += 400) {
        await api.ingestBatch(readings.slice(i, i + 400))
      }
      await refresh()
      setSelectedId(id)
      pushToast(
        'Monitoring cycle started',
        `${deteriorating ? 'A deteriorating' : 'A stable'} synthetic patient is now on the board.`
      )
    } catch (e) {
      setError(`Could not create the simulated patient: ${e.message}`)
    } finally {
      setBusy(false)
    }
  }

  /** Wipe the board -- demo hygiene, behind a confirm since it is unrecoverable. */
  const clearBoard = async () => {
    if (!patients.length) return
    if (!window.confirm(`Delete all ${patients.length} patients and their readings? This cannot be undone.`)) return
    setBusy(true)
    setError(null)
    try {
      await api.clearAll()
      setSelectedId(null)
      await refresh()
      pushToast('Board cleared', 'All patients and their readings were removed.', 'warn')
    } catch (e) {
      setError(`Could not clear the board: ${e.message}`)
    } finally {
      setBusy(false)
    }
  }

  const ranked = useMemo(() => [...patients].sort(compareByTriage), [patients])
  const filtered = useMemo(
    () => ranked.filter((p) => matchesQuery(p, query)),
    [ranked, query]
  )
  const alerting = alertCount(patients)
  const hasNoPatients = !loading && data && patients.length === 0

  const acknowledge = (aid) => {
    setAcknowledged((a) => ({ ...a, [aid]: true }))
    pushToast('Signal acknowledged', 'The alert stays in the activity log.')
  }

  return (
    <div className="app-shell">
      <Sidebar
        active={active}
        alerting={alerting}
        menuOpen={menuOpen}
        onNavigate={(label) => {
          setActive(label)
          setMenuOpen(false)
        }}
        onClose={() => setMenuOpen(false)}
        live={!!data && !error}
      />
      {menuOpen && <button className="scrim" aria-label="Close menu" onClick={() => setMenuOpen(false)} />}

      <main className="main-content">
        <header className="topbar">
          <button className="icon-btn mobile-menu" aria-label="Open navigation" onClick={() => setMenuOpen(true)}>
            <Menu size={20} />
          </button>
          <div className="breadcrumb">
            <span>North Wing</span>
            <b>/</b>
            <strong>{active}</strong>
          </div>
          <div className="top-actions">
            <span className="sync-label">
              {refreshing ? <span className="refresh-spinner" /> : <span className="pulse-dot" />}
              {refreshing ? 'Syncing' : data ? `Live · ${patients.length} patient${patients.length === 1 ? '' : 's'}` : 'Connecting'}
            </span>
            <button className="icon-btn notification" aria-label="Notifications">
              <Bell size={18} />
              {alerting > 0 && <i />}
            </button>
            <span className="avatar small">DR</span>
          </div>
        </header>

        <div className="content-wrap">
          {loading && (
            <div className="data-banner"><span className="refresh-spinner" /> Loading the ward…</div>
          )}
          {error && (
            <div className="data-banner error">
              <AlertTriangle size={14} /> Backend unavailable: {error}
              <button className="spacer" onClick={() => refresh()}>Retry</button>
            </div>
          )}
          {hasNoPatients && (
            <div className="empty-dashboard">
              <Users size={22} />
              <div>
                <b>No patients on the board</b>
                <span>Ingest a patient, or start a synthetic monitoring cycle to see the room in action.</span>
              </div>
              <button onClick={() => simulate(true)} disabled={busy}>Add a deteriorating demo</button>
            </div>
          )}

          {active !== 'Dashboard' ? (
            <SecondaryView active={active} data={data} onPatient={(id) => { setSelectedId(id); setActive('Dashboard') }} />
          ) : selected ? (
            <>
              <section className="page-intro">
                <div>
                  <div className="eyebrow">
                    <span className="pulse-dot" /> CONTINUOUS PATIENT MONITORING
                    <span className="demo-badge">SYNTHETIC</span>
                  </div>
                  <h1>Clinical signal room</h1>
                  <p>Watch the change, not just the number. Hourly sepsis risk with the crossing point and the evidence behind it.</p>
                </div>
                <div className="intro-actions">
                  <button className="outline-btn" onClick={() => simulate(false)} disabled={busy}>
                    <Activity size={16} /> Add stable
                  </button>
                  <button className="mint-btn" onClick={() => simulate(true)} disabled={busy}>
                    <Zap size={16} /> Add deteriorating
                  </button>
                  <button className="outline-btn" onClick={clearBoard} disabled={busy || !patients.length} aria-label="Clear board">
                    <Trash size={16} />
                  </button>
                </div>
              </section>

              <PatientStrip
                patient={selected}
                query={query}
                setQuery={setQuery}
                results={filtered}
                onSelect={(id) => { setSelectedId(id); setQuery('') }}
              />

              <div className="dashboard-grid">
                <div className="primary-column">
                  <RiskBanner patient={selected} threshold={threshold} />
                  <VitalsPanel patient={selected} refreshing={refreshing} />
                  <TrajectoryPanel patient={selected} threshold={threshold} range={range} setRange={setRange} />
                  <ObservationsPanel patient={selected} />
                  <div className="context-grid">
                    <TimelinePanel patient={selected} />
                    <LabsPanel patient={selected} />
                  </div>
                </div>

                <aside className="right-column">
                  <MonitoringCard patient={selected} horizon={data?.predictionHorizonHours} />
                  <IndicatorsPanel patient={selected} />
                  <AlertsPanel patient={selected} acknowledged={acknowledged} onAck={acknowledge} />
                </aside>
              </div>

              {data?.notice && (
                <div className="notice-bar"><Info size={14} /> {data.notice}</div>
              )}
            </>
          ) : (
            !loading && !hasNoPatients && !error && (
              <div className="empty-dashboard"><Users size={22} /><div><b>Select a patient</b><span>Choose someone from the ward to see their signal room.</span></div></div>
            )
          )}
        </div>
      </main>

      <div className="toast-stack" aria-live="polite">
        {toasts.map((t) => (
          <div key={t.id} className={`toast ${t.tone === 'warn' ? 'warn' : ''}`}>
            <b>{t.title}</b>
            {t.description && <span>{t.description}</span>}
          </div>
        ))}
      </div>
    </div>
  )
}

/* --------------------------------------------------------------------------- *
 * Sidebar                                                                     *
 * --------------------------------------------------------------------------- */
function Sidebar({ active, alerting, menuOpen, onNavigate, onClose, live }) {
  return (
    <aside className={`sidebar ${menuOpen ? 'open' : ''}`}>
      <div className="brand">
        <div className="brand-mark"><Activity size={22} strokeWidth={2.6} /></div>
        <div>
          <strong>SEPSIS WATCH</strong>
          <span>CLINICAL INTELLIGENCE</span>
        </div>
        <button className="icon-btn mobile-close" aria-label="Close navigation" onClick={onClose}><X size={18} /></button>
      </div>

      <div className="unit-switch">
        <span className="status-dot" />
        <div>
          <small>ACTIVE UNIT</small>
          <b>North Wing · ICU</b>
        </div>
        <ChevronDown size={15} />
      </div>

      <nav aria-label="Primary navigation">
        {NAV.map(([label, IconComp]) => (
          <button key={label} className={`nav-item ${active === label ? 'active' : ''}`} onClick={() => onNavigate(label)}>
            <IconComp size={18} />
            <span>{label}</span>
            {label === 'Alerts' && alerting > 0 && <em>{alerting}</em>}
          </button>
        ))}
      </nav>

      <div className="sidebar-foot">
        <div className="system-state">
          <span className="pulse-dot" />
          <div>
            <small>{live ? 'LIVE BACKEND' : 'DEMO MODE'}</small>
            <span>{live ? 'Scoring from the API' : 'Awaiting connection'}</span>
          </div>
        </div>
        <button className="user-card">
          <div className="avatar">DR</div>
          <div>
            <b>Dr. R. Morgan</b>
            <span>Clinician view</span>
          </div>
          <MoreHorizontal size={16} />
        </button>
      </div>
    </aside>
  )
}

/* --------------------------------------------------------------------------- *
 * Patient strip                                                               *
 * --------------------------------------------------------------------------- */
function PatientStrip({ patient, query, setQuery, results, onSelect }) {
  return (
    <section className="patient-strip">
      <div className="strip-signal"><span className="signal-line" /></div>
      <div className="patient-select">
        <div className="patient-avatar">{initials(patient.name)}</div>
        <div>
          <small>SELECTED PATIENT</small>
          <span className="select-button">
            {patient.name} <span>{patient.id} · Bed {patient.bed}</span>
          </span>
        </div>
      </div>
      <div className="patient-picker">
        <Search size={16} />
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Switch patient…"
          aria-label="Search patients"
        />
        {query && (
          <div className="picker-menu">
            {results.length ? (
              results.map((p) => (
                <button key={p.id} onClick={() => onSelect(p.id)}>
                  {p.name}
                  <span>{p.id} · {p.verdict === 'ERROR' ? 'not scored' : p.risk.level}</span>
                </button>
              ))
            ) : (
              <p>No patient matches “{query}”.</p>
            )}
          </div>
        )}
      </div>
      <div className="last-update">
        <Clock3 size={15} />
        <span>Last updated<br /><b>{patient.updated}</b></span>
      </div>
    </section>
  )
}

/* --------------------------------------------------------------------------- *
 * Risk banner                                                                 *
 * --------------------------------------------------------------------------- */
function RiskBanner({ patient, threshold }) {
  const tone = toneFor(patient)
  const indicator =
    patient.verdict === 'ERROR'
      ? patient.error || 'Not scored'
      : patient.verdict === 'INSUFFICIENT'
        ? `Only ${patient.hoursOnGrid} h of history — score withheld`
        : patient.risk.contributingIndicators?.[0] ?? 'No dominant indicator'

  const levelText =
    patient.verdict === 'ERROR' ? 'Not scored'
      : patient.verdict === 'INSUFFICIENT' ? 'Insufficient history'
        : patient.risk.level

  const showScore = patient.verdict === 'ALERT' || patient.verdict === 'OK'

  return (
    <section className="risk-banner">
      <div className={`risk-symbol ${tone}`}>
        {tone === 'low' ? <ShieldCheck size={23} /> : <AlertTriangle size={23} />}
      </div>
      <div className="risk-copy">
        <small>Current sepsis risk</small>
        <h2>{levelText} {showScore && <span>risk level</span>}</h2>
        <p><span className="mini-bar" /> {indicator}</p>
      </div>
      <div className={`risk-score ${tone}`}>
        <small>Risk score</small>
        <strong>{showScore ? patient.risk.score : '—'}</strong>
        <span>/ 100</span>
      </div>
    </section>
  )
}

/* --------------------------------------------------------------------------- *
 * Vitals                                                                      *
 * --------------------------------------------------------------------------- */
function VitalsPanel({ patient, refreshing }) {
  const v = patient.vitals
  const cells = [
    ['Heart rate', num(v.heartRate), 'BPM', 'heartRate'],
    ['Temperature', num(v.temperature), '°C', 'temperature'],
    ['Blood pressure', v.bloodPressure ?? null, 'mmHg', 'systolicBloodPressure'],
    ['Respiratory rate', num(v.respiratoryRate), '/ min', 'respiratoryRate'],
    ['SpO₂', num(v.spo2), '%', 'spo2'],
  ]
  return (
    <section className="panel vitals-panel">
      <div className="panel-heading">
        <div><small>Live vitals</small><h3>Current readings</h3></div>        <span className="live-chip">
          {refreshing ? <span className="refresh-spinner" /> : <span className="pulse-dot" />}
          {refreshing ? 'Syncing' : 'Latest hour'}
        </span>
      </div>
      <div className="vitals-grid">
        {cells.map(([label, value, unit, key]) => {
          const tone = vitalTone(patient, key)
          const width = { none: 0, ok: 25, warn: 65, crit: 100 }[tone]
          return (
            <div className="vital" key={label}>
              <div className="vital-top">
                <span>{label}</span>
                <span className={`vital-state ${tone}`} />
              </div>
              {value == null ? (
                <strong className="absent">—</strong>
              ) : (
                <strong>{value}</strong>
              )}
              <small>{unit}</small>
              <div className="vital-line"><span className={tone === 'crit' ? 'crit' : tone === 'warn' ? 'warn' : ''} style={{ width: `${width}%` }} /></div>
            </div>
          )
        })}
      </div>
    </section>
  )
}

/* --------------------------------------------------------------------------- *
 * Trajectory                                                                  *
 * --------------------------------------------------------------------------- */
function TrajectoryPanel({ patient, threshold, range, setRange }) {
  const full = patient.riskTrajectory ?? []
  // The range tabs slice the real per-hour series to its last N hours.
  const points = useMemo(() => {
    if (!full.length) return []
    const latest = full[full.length - 1].hour
    return full.filter((p) => p.hour > latest - range)
  }, [full, range])

  const crossed = patient.crossedAtHour != null
  const lead = patient.leadTimeHours

  return (
    <section className="panel trend-panel">
      <div className="panel-heading">
        <div>
          <small>Risk trajectory</small>
          <h3>
            Hourly sepsis risk
            {crossed ? (
              <span className="trend-up">↗ crossed h+{patient.crossedAtHour}{lead ? ` · ${lead} h ago` : ''}</span>
            ) : (
              <span className="trend-flat">↦ never crossed</span>
            )}
          </h3>
        </div>
        <div className="range-tabs">
          {[6, 12, 24].map((r) => (
            <button key={r} className={range === r ? 'selected' : ''} onClick={() => setRange(r)}>{r}H</button>
          ))}
        </div>
      </div>
      {points.length >= 2 ? (
        <Trajectory points={points} threshold={threshold} />
      ) : (
        <div className="chart-empty">
          {patient.verdict === 'ERROR'
            ? 'This patient could not be scored.'
            : `Only ${patient.hoursOnGrid} h on the grid — the trajectory needs at least two hourly points.`}
        </div>
      )}
      <div className="chart-footer">
        <span>Early detection is about when risk crosses the line, not today's number.</span>
        <b>Alert threshold {threshold}</b>
      </div>
    </section>
  )
}

/* --------------------------------------------------------------------------- *
 * Observations (incl. honest "not monitored")                                 *
 * --------------------------------------------------------------------------- */
function ObservationsPanel({ patient }) {
  const v = patient.vitals
  const o = patient.organFunction ?? {}
  const s = patient.risk?.scores ?? {}
  // Fields this feed genuinely carries...
  const measured = [
    ['MAP', num(v.meanArterialPressure), 'mmHg'],
    ['Glucose', num(v.glucose), 'mg/dL'],
    ['Lactate', num(o.lactate), 'mmol/L'],
    ['WBC count', num(o.wbc), '×10⁹/L'],
    ['Platelets', num(o.platelets), '×10⁹/L'],
    ['Bilirubin', num(o.bilirubin), 'mg/dL'],
    ['Creatinine', num(o.creatinine), 'mg/dL'],
    ['NEWS2 / qSOFA', s.news2 != null || s.qsofa != null ? `${s.news2 ?? '—'} / ${s.qsofa ?? '—'}` : null, ''],
  ]
  // ...and those the contract defines but the feed never sends.
  const notMonitored = patient.notMonitored ?? []
  const NM_LABEL = {
    oxygenSupport: 'Oxygen support',
    mentalStatus: 'Mental status',
    urineOutputMlPerHour: 'Urine output',
    capillaryRefillSeconds: 'Capillary refill',
    bloodCultureStatus: 'Blood culture',
  }

  return (
    <section className="panel observations-panel">
      <div className="panel-heading">
        <div><small>Additional observations</small><h3>Bedside context</h3></div>
      </div>
      <div className="observation-grid">
        {measured.map(([label, value, unit]) => (
          <div className={`observation ${value == null ? 'absent' : ''}`} key={label}>
            <span>{label}</span>
            <b>{value == null ? '—' : value} {value != null && unit && <small>{unit}</small>}</b>
          </div>
        ))}
        {notMonitored.map((field) => (
          <div className="observation absent" key={field}>
            <span>{NM_LABEL[field] ?? field}</span>
            <b>Not monitored</b>
          </div>
        ))}
      </div>
    </section>
  )
}

/* --------------------------------------------------------------------------- *
 * Timeline + labs                                                             *
 * --------------------------------------------------------------------------- */
function TimelinePanel({ patient }) {
  const events = patient.timeline ?? []
  return (
    <div className="panel context-panel">
      <div className="panel-heading">
        <div><small>Patient timeline</small><h3>Recent events</h3></div>
        <Clock3 size={17} />
      </div>
      {events.length ? (
        <div className="timeline">
          {events.map((e) => (
            <div key={e.id}>
              <i className={`timeline-dot ${/cross|escal/i.test(e.label) ? 'amber' : ''}`} />
              <span>
                <b>{e.label}</b>
                <small>{e.timestamp}{e.detail ? ` · ${e.detail}` : ''}</small>
              </span>
            </div>
          ))}
        </div>
      ) : (
        <div className="empty-state"><Clock3 size={17} /><p>No timeline events yet.</p></div>
      )}
    </div>
  )
}

function LabsPanel({ patient }) {
  const labs = patient.labs ?? []
  return (
    <div className="panel context-panel">
      <div className="panel-heading">
        <div><small>Lab data</small><h3>Latest results</h3></div>
        <FileText size={17} />
      </div>
      {labs.length ? (
        <div className="lab-list">
          {labs.map((lab) => (
            <div key={lab.name}>
              <span>{lab.name}</span>
              <b className={lab.status === 'critical' ? 'lab-crit' : lab.status === 'attention' ? 'lab-warn' : ''}>
                {lab.value} <small>{lab.unit}</small>
              </b>
            </div>
          ))}
        </div>
      ) : (
        <div className="empty-state"><FileText size={17} /><p>No labs ingested for this patient.</p></div>
      )}
      <div className="demo-footnote">Values are synthetic and for interface demonstration only.</div>
    </div>
  )
}

/* --------------------------------------------------------------------------- *
 * Monitoring summary (replaces the reference's static cycle card)             *
 * --------------------------------------------------------------------------- */
function MonitoringCard({ patient, horizon }) {
  const crossed = patient.crossedAtHour != null
  const hero = crossed ? patient.leadTimeHours ?? 0 : patient.hoursOnGrid
  const heroLabel = crossed ? 'h of lead time' : 'h on the grid'
  const observed = patient.featuresObserved ?? 0
  const total = patient.nFeatures ?? 0
  const pct = total ? Math.round((observed / total) * 100) : 0

  return (
    <section className="cycle-card">
      <div className="panel-heading">
        <div><small>Monitoring</small><h3>{crossed ? 'Lead time' : 'History'}</h3></div>
        <Clock3 size={18} />
      </div>
      <div
        className="cycle-ring"
        style={{ background: `conic-gradient(var(--sage) 0 ${pct}%, #e4ebe5 ${pct}% 100%)` }}
      >
        <div>
          <strong>{hero}</strong>
          <span>{heroLabel}</span>
        </div>
      </div>
      <div className="cycle-meta">
        <span><i className="done-dot" /> {patient.readings?.toLocaleString() ?? 0} readings</span>
        <span><i className="current-dot" /> {observed}/{total} features</span>
      </div>
      <div className="cycle-bar"><span style={{ width: `${pct}%` }} /></div>
      {horizon != null && (
        <div className="demo-footnote">Model trained to fire {horizon} h ahead of onset.</div>
      )}
    </section>
  )
}

/* --------------------------------------------------------------------------- *
 * Clinical indicators (real SHAP drivers, not fabricated rows)                *
 * --------------------------------------------------------------------------- */
function IndicatorsPanel({ patient }) {
  // The model's own signed contributions for the scored hour. Only the ones
  // pushing risk up read as indicators of concern; the rest are protective.
  const drivers = (patient.topFeatures ?? []).filter((d) => d.contribution > 0).slice(0, 5)
  const scoreable = patient.verdict === 'ALERT' || patient.verdict === 'OK'

  return (
    <section className="panel indicators">
      <div className="panel-heading">
        <div><small>Risk factors</small><h3>Clinical indicators</h3></div>
        <span className={`count ${drivers.length ? '' : 'quiet'}`}>{drivers.length}</span>
      </div>
      {!scoreable ? (
        <div className="empty-state"><ShieldCheck size={22} /><p>No score to explain yet.</p></div>
      ) : drivers.length ? (
        drivers.map((d) => (
          <div className="indicator" key={d.feature}>
            <div className="indicator-icon"><TrendingUp size={13} /></div>
            <div>
              <b>{d.label}</b>
              <span>{d.value == null ? 'raising risk' : `value ${d.value} · raising risk`}</span>
            </div>
          </div>
        ))
      ) : (
        <div className="empty-state"><ShieldCheck size={22} /><p>No features are currently raising risk.</p></div>
      )}
    </section>
  )
}

/* --------------------------------------------------------------------------- *
 * Alerts (real events, acknowledgement survives polling)                      *
 * --------------------------------------------------------------------------- */
function AlertsPanel({ patient, acknowledged, onAck }) {
  const alerts = patient.alerts ?? []
  const open = alerts.filter((a) => !acknowledged[a.id])
  const ackedHere = alerts.length - open.length

  return (
    <section className="panel alerts">
      <div className="panel-heading">
        <div><small>Attention queue</small><h3>Active alerts</h3></div>
        <span className={`alert-count ${open.length ? '' : 'quiet'}`}>{open.length}</span>
      </div>
      {open.length ? (
        open.map((a) => (
          <div className="alert-row" key={a.id}>
            <span className={`alert-pin ${a.severity}`} />
            <div>
              <b>{a.title}</b>
              <span>{a.description}</span>
              <small>{a.createdAt}</small>
            </div>
            <button className="ack-btn" aria-label={`Acknowledge ${a.title}`} onClick={() => onAck(a.id)}>
              <Check size={15} />
            </button>
          </div>
        ))
      ) : (
        <div className="empty-state"><Check size={17} /><p>{alerts.length ? 'All alerts acknowledged.' : 'No active alerts for this patient.'}</p></div>
      )}
      {ackedHere > 0 && (
        <div className="acknowledged"><Check size={14} /> {ackedHere} signal{ackedHere > 1 ? 's' : ''} acknowledged</div>
      )}
    </section>
  )
}

/* --------------------------------------------------------------------------- *
 * Secondary nav views                                                         *
 * --------------------------------------------------------------------------- */
function SecondaryView({ active, data, onPatient }) {
  const patients = data?.patients ?? []
  const labels = {
    Patients: 'Patient directory',
    Alerts: 'Attention queue',
    Monitoring: 'Monitoring cycles',
    Analytics: 'Unit analytics',
    Settings: 'Workspace settings',
  }

  if (active === 'Patients') {
    return (
      <section className="secondary-view">
        <div className="eyebrow"><Activity size={14} /> SEPSIS WATCH / PATIENTS</div>
        <h1>{labels.Patients}</h1>
        <p className="secondary-lede">Every patient the API is currently scoring, in triage order.</p>
        <div className="ward-list">
          {patients.length ? (
            [...patients].sort(compareByTriage).map((p) => {
              const tone = toneFor(p)
              return (
                <button className="patient-row" key={p.id} onClick={() => onPatient(p.id)}>
                  <div className="patient-avatar mini">{initials(p.name)}</div>
                  <div>
                    <b>{p.name}</b>
                    <span>{p.id} · Bed {p.bed}</span>
                  </div>
                  <strong className={`risk-text ${tone}`}>
                    {p.verdict === 'ERROR' ? 'Not scored' : p.verdict === 'INSUFFICIENT' ? 'Thin history' : p.risk.level}
                  </strong>
                  <span className={`rail-risk ${tone}`}>{p.verdict === 'ALERT' || p.verdict === 'OK' ? p.risk.score : '—'}</span>
                  <ChevronDown size={16} />
                </button>
              )
            })
          ) : (
            <div className="empty-state"><Users size={17} /><p>No patients on the board.</p></div>
          )}
        </div>
      </section>
    )
  }

  if (active === 'Analytics') {
    const scored = patients.filter(isTriageable)
    const alerting = alertCount(patients)
    const avg = scored.length
      ? Math.round((scored.reduce((s, p) => s + p.risk.score, 0) / scored.length))
      : null
    const withLead = patients.filter((p) => p.leadTimeHours != null)
    return (
      <section className="secondary-view">
        <div className="eyebrow"><Activity size={14} /> SEPSIS WATCH / ANALYTICS</div>
        <h1>{labels.Analytics}</h1>
        <p className="secondary-lede">A quick read on the ward, computed from the same payload the board polls.</p>
        <div className="secondary-card">
          <div className="kv-grid">
            <div className="kv"><span>Patients monitored</span><b>{patients.length}</b></div>
            <div className="kv"><span>Currently alerting</span><b>{alerting}</b></div>
            <div className="kv"><span>Mean risk score</span><b>{avg == null ? '—' : avg}<small> / 100</small></b></div>
            <div className="kv"><span>Crossed threshold</span><b>{withLead.length}</b></div>
          </div>
        </div>
      </section>
    )
  }

  // Alerts / Monitoring / Settings share a simple summary card.
  const summary = {
    Alerts: `${alertCount(patients)} signal${alertCount(patients) === 1 ? '' : 's'} need review`,
    Monitoring: `${patients.length} patient${patients.length === 1 ? '' : 's'} under continuous monitoring`,
    Settings: 'Workspace ready',
  }
  return (
    <section className="secondary-view">
      <div className="eyebrow"><Activity size={14} /> SEPSIS WATCH / {active.toUpperCase()}</div>
      <h1>{labels[active] ?? active}</h1>
      <p className="secondary-lede">A lightweight operational view over the same monitoring data.</p>
      <div className="secondary-card">
        <div className="secondary-icon"><Activity size={25} /></div>
        <h3>{summary[active] ?? 'Ready'}</h3>
        <p>Use the Dashboard to switch patients, follow live risk trajectories, acknowledge alerts, and inspect the evidence behind each score.</p>
        {patients.length > 0 && (
          <button className="mint-btn" onClick={() => onPatient([...patients].sort(compareByTriage)[0].id)}>
            Open dashboard <ChevronDown size={16} />
          </button>
        )}
      </div>
    </section>
  )
}
