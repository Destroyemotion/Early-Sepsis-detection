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

async function get(path) {
  const res = await fetch(path, { headers: { Accept: 'application/json' } })
  if (!res.ok) throw await readError(res)
  return res.json()
}

async function post(path, body) {
  const res = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok) throw await readError(res)
  return res.json()
}

export const health = () => get('/health')
export const modelInfo = () => get('/api/model')
export const listPatients = () => get('/api/patients')
export const getHourly = (id) => get(`/api/patients/${encodeURIComponent(id)}/hourly`)

/** Risk for the most recent hour, plus trajectory and per-feature attribution. */
export const getPrediction = (id, threshold) =>
  get(
    `/api/patients/${encodeURIComponent(id)}/predict` +
      (threshold == null ? '' : `?threshold=${threshold}`)
  )

export const ingestBatch = (readings) => post('/api/ingest/batch', readings)

export const upsertPatient = (id, attrs) =>
  fetch(`/api/patients/${encodeURIComponent(id)}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(attrs),
  }).then(async (res) => {
    if (!res.ok) throw await readError(res)
    return res.json()
  })
