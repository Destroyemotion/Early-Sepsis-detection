/**
 * Triage rule tests -- `node --test src/triage.test.mjs` from frontend/.
 *
 * Node's built-in test runner, so there is no jest/vitest to install. These are
 * the rules that decide what a clinician looks at first, which is exactly the
 * kind of logic that should not be verified by squinting at a browser.
 */

import test from 'node:test'
import assert from 'node:assert/strict'

import { alertCount, compareByTriage, isTriageable, matchesQuery, toneFor } from './triage.js'

/** A dashboard patient, with only the fields the triage rules read. */
const patient = (id, probability, level, extra = {}) => ({
  id,
  name: id,
  bed: 'B-01',
  verdict: probability >= 0.15 ? 'ALERT' : 'OK',
  sufficientHistory: true,
  risk: { level, score: Math.round(probability * 100), probability },
  ...extra,
})

const thin = (id) => ({
  id,
  name: id,
  verdict: 'INSUFFICIENT',
  sufficientHistory: false,
  risk: { level: 'Unknown', score: 0, probability: 0.42 },
})

const broken = (id) => ({
  id,
  name: id,
  verdict: 'ERROR',
  sufficientHistory: false,
  risk: { level: 'Unknown', score: 0, probability: 0 },
  error: 'No readings ingested yet.',
})

test('toneFor mirrors the level the server decided', () => {
  assert.equal(toneFor(patient('a', 0.02, 'Low')), 'low')
  assert.equal(toneFor(patient('a', 0.09, 'Moderate')), 'moderate')
  assert.equal(toneFor(patient('a', 0.3, 'High')), 'high')
  assert.equal(toneFor(patient('a', 0.9, 'Critical')), 'critical')
})

test('toneFor refuses to colour a patient the model cannot stand behind', () => {
  // Both of these carry a probability. Neither may be shown as a risk band:
  // thin history means the rolling features are empty, ERROR means no score.
  assert.equal(toneFor(thin('a')), 'unknown')
  assert.equal(toneFor(broken('b')), 'unknown')
  assert.equal(toneFor(null), 'unknown')
  assert.equal(toneFor({ verdict: 'OK', risk: { level: 'Elevated' } }), 'unknown')
})

test('isTriageable requires a probability and enough history', () => {
  assert.equal(isTriageable(patient('a', 0.3, 'High')), true)
  assert.equal(isTriageable(thin('a')), false)
  assert.equal(isTriageable(broken('a')), false)
  assert.equal(isTriageable({ id: 'a', risk: {} }), false)
  assert.equal(isTriageable(undefined), false)
})

test('the rail ranks by risk, then thin history, then failures', () => {
  const rows = [
    broken('z-broken'),
    patient('low', 0.04, 'Low'),
    thin('m-thin'),
    patient('critical', 0.93, 'Critical'),
    patient('high', 0.42, 'High'),
  ]
  assert.deepEqual(
    [...rows].sort(compareByTriage).map((p) => p.id),
    ['critical', 'high', 'low', 'm-thin', 'z-broken']
  )
})

test('equal risks break on id so rows do not swap under the cursor', () => {
  const rows = [patient('b', 0.5, 'High'), patient('a', 0.5, 'High')]
  const once = [...rows].sort(compareByTriage).map((p) => p.id)
  const twice = [...rows].reverse().sort(compareByTriage).map((p) => p.id)
  assert.deepEqual(once, ['a', 'b'])
  assert.deepEqual(once, twice)
})

test('a thin-history patient outranks one that failed to score', () => {
  assert.ok(compareByTriage(thin('a'), broken('a')) < 0)
  assert.ok(compareByTriage(broken('a'), thin('a')) > 0)
})

test('matchesQuery searches name, id and bed, and an empty query matches all', () => {
  const p = { id: 'PT-1042', name: 'Septic Early', bed: 'B-12' }
  assert.equal(matchesQuery(p, ''), true)
  assert.equal(matchesQuery(p, '   '), true)
  assert.equal(matchesQuery(p, 'septic'), true)
  assert.equal(matchesQuery(p, '1042'), true)
  assert.equal(matchesQuery(p, 'b-12'), true)
  assert.equal(matchesQuery(p, 'B-12'), true)
  assert.equal(matchesQuery(p, 'nobody'), false)
})

test('matchesQuery tolerates half-populated rows', () => {
  assert.equal(matchesQuery({ id: 'x' }, 'x'), true)
  assert.equal(matchesQuery({}, 'x'), false)
  assert.equal(matchesQuery(null, ''), true)
})

test('alertCount counts only ALERT verdicts', () => {
  const rows = [
    patient('a', 0.9, 'Critical'),
    patient('b', 0.2, 'High'),
    patient('c', 0.01, 'Low'),
    thin('d'),
    broken('e'),
  ]
  assert.equal(alertCount(rows), 2)
  assert.equal(alertCount([]), 0)
  assert.equal(alertCount(undefined), 0)
})
