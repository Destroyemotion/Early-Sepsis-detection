/**
 * Bedside simulator: generates a realistic ICU stay and posts it to
 * /api/ingest/batch.
 *
 * Why this lives in the frontend: an empty database makes the dashboard
 * unreviewable. One click produces a patient with real device cadences, so the
 * ingestion -> resampling -> scoring path can be demonstrated end to end
 * without a data feed.
 *
 * Cadences match the stated device behaviour, which is the whole reason the
 * backend has to resample:
 *   every  5 min  HR, O2Sat, SBP, DBP, MAP, Resp, Temp
 *   every 10 min  ShockIndex
 *   every  4 h    Lactate, WBC, Platelets, Creatinine
 *   every 12 h    Bilirubin_total
 *
 * Temp is included deliberately. The trained model leans heavily on
 * temperature-derived features, so a feed without it produces systematically
 * low risk scores - see the `warnings` array the /predict endpoint returns.
 */

const randn = () => {
  // Box-Muller: physiological noise is roughly Gaussian, not uniform.
  let u = 0
  let v = 0
  while (u === 0) u = Math.random()
  while (v === 0) v = Math.random()
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v)
}

const round = (x, dp = 1) => Number(x.toFixed(dp))
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x))

/**
 * @param {object}  opts
 * @param {string}  opts.patientId
 * @param {number}  opts.hours          Length of stay to synthesise.
 * @param {boolean} opts.deteriorating  Septic trajectory vs. stable patient.
 * @param {number}  opts.onsetHour      Hour at which deterioration begins.
 * @param {number}  [opts.peakSeverity] Ceiling on how far this patient
 *   decompensates, 0..1. Omit and a random ceiling is drawn per patient.
 * @returns {Array} readings ready for POST /api/ingest/batch
 */
export function buildStay({
  patientId,
  hours = 24,
  deteriorating = true,
  onsetHour = 14,
  peakSeverity,
} = {}) {
  const readings = []
  const end = Date.now()
  const start = end - hours * 3600_000

  // How far this particular patient decompensates. Drawing a random ceiling per
  // patient is what keeps a ward of "deteriorating" admissions from all pegging
  // at risk 1.00: the model was fit on over-separable synthetic data, so a
  // patient driven all the way to the physiological extreme snaps to the top of
  // the range. Capping each patient at a random severity spreads the board out
  // — some only ever drift to a watch-level abnormality, others go fully septic.
  const sevMax = deteriorating
    ? clamp(peakSeverity ?? 0.4 + 0.6 * Math.random(), 0, 1)
    : 0

  // `sev` ramps 0 -> sevMax through onsetHour and drives every signal
  // coherently, so the vitals move together the way they do in real
  // decompensation rather than drifting independently.
  //
  // Logistic, not linear-from-a-standing-start. A ramp that begins abruptly at
  // onsetHour makes every feature jump in the same hour, and the model - whose
  // boundary is already sharp because it was fit on synthetic data - snaps from
  // 0.00 to its ceiling in a single step. A curve is the honest shape anyway:
  // sepsis announces itself in hours of drift, and those drifting hours are
  // precisely the lead time this system claims to buy.
  const steep = 0.4
  const severity = (h) =>
    sevMax === 0 ? 0 : sevMax / (1 + Math.exp(-steep * (h - onsetHour)))

  const at = (ms) => new Date(ms).toISOString()

  for (let ms = start; ms <= end; ms += 5 * 60_000) {
    const h = (ms - start) / 3600_000
    const s = severity(h)

    const HR = clamp(78 + 46 * s + 3.2 * randn(), 35, 210)
    const SBP = clamp(122 - 34 * s + 4.5 * randn(), 55, 200)
    const DBP = clamp(74 - 20 * s + 3.4 * randn(), 30, 130)
    const Resp = clamp(16 + 12 * s + 1.3 * randn(), 6, 55)
    const O2Sat = clamp(98 - 7 * s + 0.8 * randn(), 65, 100)
    const Temp = clamp(36.8 + 1.9 * s + 0.16 * randn(), 34.5, 41.5)

    readings.push({
      patient_id: patientId,
      timestamp: at(ms),
      HR: round(HR),
      SBP: round(SBP),
      DBP: round(DBP),
      MAP: round((SBP + 2 * DBP) / 3),
      Resp: round(Resp),
      O2Sat: round(O2Sat),
      Temp: round(Temp, 2),
    })

    // ShockIndex every 10 minutes. The backend recomputes it from hourly-mean
    // HR/SBP to match training, so this is stored for the audit trail.
    if (Math.round((ms - start) / 60_000) % 10 === 0) {
      readings.push({
        patient_id: patientId,
        timestamp: at(ms),
        ShockIndex: round(HR / Math.max(1, SBP), 3),
        // Clamped at 0: SBP and DBP carry independent noise, so an extreme
        // draw could invert them, and the API rejects a negative pulse
        // pressure with a 422 that would stall the whole ingest.
        PulsePressure: round(Math.max(0, SBP - DBP)),
      })
    }
  }

  // Labs on their own slow clocks.
  for (let h = 0; h <= hours; h += 4) {
    const s = severity(h)
    readings.push({
      patient_id: patientId,
      timestamp: at(start + h * 3600_000),
      Lactate: round(clamp(1.1 + 4.6 * s + 0.22 * randn(), 0.2, 20), 2),
      WBC: round(clamp(8.2 + 11 * s + 1.1 * randn(), 0.5, 60), 1),
      Creatinine: round(clamp(0.9 + 1.6 * s + 0.12 * randn(), 0.2, 12), 2),
      Platelets: round(clamp(238 - 96 * s + 14 * randn(), 8, 700)),
      BUN: round(clamp(15 + 26 * s + 2.4 * randn(), 3, 160)),
      Glucose: round(clamp(104 + 52 * s + 9 * randn(), 40, 520)),
      Potassium: round(clamp(4.1 + 0.5 * s + 0.16 * randn(), 2.2, 7.5), 2),
      Hct: round(clamp(37 - 5 * s + 1.3 * randn(), 15, 60), 1),
      Hgb: round(clamp(12.6 - 1.9 * s + 0.5 * randn(), 5, 20), 1),
    })
  }

  for (let h = 0; h <= hours; h += 12) {
    const s = severity(h)
    readings.push({
      patient_id: patientId,
      timestamp: at(start + h * 3600_000),
      Bilirubin_total: round(clamp(0.7 + 2.4 * s + 0.11 * randn(), 0.1, 30), 2),
    })
  }

  // Chronological order keeps the ingest log readable; the backend sorts anyway.
  readings.sort((a, b) => a.timestamp.localeCompare(b.timestamp))
  return readings
}

/** Static attributes, needed for feature parity with training. */
export function buildDemographics() {
  return {
    Age: Math.round(clamp(64 + 13 * randn(), 19, 96)),
    Gender: Math.random() < 0.5 ? 0 : 1,
    HospAdmTime: round(-clamp(Math.abs(6 + 9 * randn()), 0.2, 120), 2),
  }
}

export const newPatientId = () =>
  `SIM-${String(Math.floor(Math.random() * 9000) + 1000)}`
