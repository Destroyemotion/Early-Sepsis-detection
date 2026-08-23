/**
 * Thin client for the FastAPI sepsis service.
 *
 * All paths are same-origin and relative; `vite.config.js` proxies /api and
 * /health to the backend on :8000. That keeps the browser out of CORS entirely
 * in development and means production only needs a reverse-proxy rule.
 */

/** FastAPI returns errors as {detail: string | [{msg, loc}]}. Flatten both. */
async function readError(res) {
  let detail
  try {
    const body = await res.json()
    detail = body?.detail
  } catch {
    detail = null
  }
  if (Array.isArray(detail)) {
    detail = detail.map((d) => d?.msg || JSON.stringify(d)).join('; ')
  }
  return new Error(detail || `${res.status} ${res.statusText}`)
}

/**
 * Origin the API lives on.
 *
 * Empty in development: the paths below stay same-origin and relative, and
 * `vite.config.js` proxies /api and /health to the backend on :8000, so the
 * browser never sees CORS. In a production build -- e.g. the static bundle
 * Vercel serves -- there is no dev proxy, so set `VITE_API_BASE_URL` at build
 * time to the backend's public HTTPS origin (e.g. https://api.example.com) and
 * every request goes straight there. Must be HTTPS: an HTTPS page cannot call
 * an HTTP API (the browser blocks it as mixed content).
 *
 * `import.meta.env` is undefined outside Vite (e.g. the Node test runner), so
 * it is read defensively; the trailing slash is trimmed so we never double up.
 */
const API_BASE = (import.meta.env?.VITE_API_BASE_URL ?? '').replace(/\/+$/, '')
const apiUrl = (path) => `${API_BASE}${path}`

async function get(path) {
  const res = await fetch(apiUrl(path), { headers: { Accept: 'application/json' } })
  if (!res.ok) throw await readError(res)
  return res.json()
}

async function post(path, body) {
  const res = await fetch(apiUrl(path), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok) throw await readError(res)
  return res.json()
}

async function del(path) {
  const res = await fetch(apiUrl(path), {
    method: 'DELETE',
    headers: { Accept: 'application/json' },
  })
  if (!res.ok) throw await readError(res)
  return res.json()
}

export const health = () => get('/health')
export const modelInfo = () => get('/api/model')
export const listPatients = () => get('/api/patients')
export const getHourly = (id) => get(`/api/patients/${encodeURIComponent(id)}/hourly`)

/**
 * The whole ward, scored, in one request.
 *
 * This is what the dashboard polls. One call rather than one-per-patient
 * matters for more than round trips: every patient in the payload shares a
 * single `fetchedAt`, so the board can never show two patients scored seconds
 * apart as though they were simultaneous, and there is exactly one loading
 * state to render instead of N.
 */
export const getDashboard = (threshold) =>
  get('/api/dashboard' + (threshold == null ? '' : `?threshold=${threshold}`))

/** Risk for the most recent hour, plus trajectory and per-feature attribution. */
export const getPrediction = (id, threshold) =>
  get(
    `/api/patients/${encodeURIComponent(id)}/predict` +
      (threshold == null ? '' : `?threshold=${threshold}`)
  )

export const ingestBatch = (readings) => post('/api/ingest/batch', readings)

export const upsertPatient = (id, attrs) =>
  fetch(apiUrl(`/api/patients/${encodeURIComponent(id)}`), {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(attrs),
  }).then(async (res) => {
    if (!res.ok) throw await readError(res)
    return res.json()
  })

/** Discharge one patient: drops their readings and their attribute record. */
export const deletePatient = (id) =>
  del(`/api/patients/${encodeURIComponent(id)}`)

/**
 * Wipe every patient. `confirm=true` is required by the API precisely because
 * this is unrecoverable -- the time-series collection is dropped, not filtered.
 */
export const clearAll = () => del('/api/patients?confirm=true')
