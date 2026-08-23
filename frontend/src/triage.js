/**
 * Triage rules: how a scored patient becomes a colour and a position in the queue.
 *
 * These live in a plain module rather than inside App.jsx for one reason -- they
 * decide what a clinician sees first, so they should be testable without a
 * browser. `node --test src/triage.test.mjs` covers them.
 *
 * A patient from `GET /api/dashboard` looks like:
 *   { id, name, verdict, sufficientHistory, risk: { level, score, probability } }
 * and, when scoring failed for that patient specifically:
 *   { id, verdict: "ERROR", error: "..." }
 *
 * Note what is *not* here: no thresholds. The server owns the alert threshold
 * and the banding, and it sends `verdict` and `risk.level` already decided. If
 * the client re-derived them from `probability` there would be two answers to
 * the same question, and the one on screen would be the untested one.
 */

/** CSS tone for a patient's risk level. Anything unscored reads as neutral. */
export function toneFor(patient) {
  if (!patient || patient.verdict === 'ERROR' || patient.verdict === 'INSUFFICIENT') {
    return 'unknown'
  }
  const level = String(patient.risk?.level ?? '').toLowerCase()
  return ['low', 'moderate', 'high', 'critical'].includes(level) ? level : 'unknown'
}

/**
 * True when the score is real enough to rank and colour a patient by.
 *
 * `sufficientHistory: false` exists because a patient with an hour of data
 * still gets a number from the model, and that number looks exactly as
 * authoritative as a well-supported one. The rolling 3/6/12-hour features the
 * model leans on are still mostly empty, so the honest thing is to withhold
 * the band rather than colour it.
 */
export function isTriageable(patient) {
  return (
    typeof patient?.risk?.probability === 'number' &&
    patient.sufficientHistory !== false &&
    patient.verdict !== 'ERROR'
  )
}

/**
 * Sort comparator for the ward rail, so it reads top-down as "who needs me
 * now": scored patients by risk descending, then patients whose history is too
 * thin to rank, then anything that failed to score. Ties break on id so the
 * order is stable across the refresh and rows don't swap under the cursor.
 *
 * The server sorts the payload the same way. This is not redundant: the board
 * re-sorts locally after an acknowledgement or a filter, and a client that
 * quietly depended on server order would reshuffle differently from how it
 * first rendered.
 */
export function compareByTriage(a, b) {
  const ta = isTriageable(a)
  const tb = isTriageable(b)
  if (ta && tb) {
    const ra = a.risk.probability
    const rb = b.risk.probability
    if (ra !== rb) return rb - ra
    return String(a.id).localeCompare(String(b.id))
  }
  if (ta !== tb) return ta ? -1 : 1
  // Neither is rankable. A thin-history patient still outranks one that failed
  // to score outright: it has data, just not enough of it yet.
  const ha = a?.verdict !== 'ERROR'
  const hb = b?.verdict !== 'ERROR'
  if (ha !== hb) return ha ? -1 : 1
  return String(a?.id ?? '').localeCompare(String(b?.id ?? ''))
}

/**
 * Free-text match across the fields printed on a ward row.
 *
 * Deliberately a pure function of (patient, query): the reference
 * implementation memoised the filtered list on `[query]` alone while reading
 * the patient array from an enclosing scope, so a refreshed ward silently kept
 * showing the previous poll's rows until someone typed another character.
 */
export function matchesQuery(patient, query) {
  const q = String(query ?? '').trim().toLowerCase()
  if (!q) return true
  return `${patient?.name ?? ''} ${patient?.id ?? ''} ${patient?.bed ?? ''}`
    .toLowerCase()
    .includes(q)
}

/** Count of patients the board should be shouting about. */
export function alertCount(patients) {
  return (patients ?? []).filter((p) => p.verdict === 'ALERT').length
}
