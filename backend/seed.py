#!/usr/bin/env python3
"""Seed the running API with a synthetic ICU ward.

Why this exists: the dashboard's "Admit case" button creates one patient at a
time, which is fine for checking the plumbing but makes a poor board. A demo
needs a ward -- several patients at different stages, so the triage ordering,
the lead-time story and the guard rails are all visible at once.

The cohort is chosen so every state the UI can render is on screen:

    septic-early    deteriorates from h+8   -> ALERT, long lead time
    septic-late     deteriorates from h+20  -> ALERT, crossing near the edge
    slow-burn       shallow ramp            -> WATCH, drifting but not firing
    stable-1/2      no deterioration        -> STABLE
    just-admitted   2 h of readings         -> INSUFFICIENT (history guard)
    no-temp-feed    septic, Temp omitted    -> ALERT + data-quality warning

Standard library only, on purpose: it has to run from any interpreter on any
machine without touching the venv or installing a client.

    python seed.py                       seed http://127.0.0.1:8000
    python seed.py --url http://host:80  seed elsewhere
    python seed.py --clear               wipe the board first
    python seed.py --dry-run out.json    generate without an API, for testing
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

DEFAULT_URL = "http://127.0.0.1:8000"
BATCH_SIZE = 400
TIMEOUT_S = 30

# --------------------------------------------------------------------------- #
# Physiology                                                                   #
# --------------------------------------------------------------------------- #
# Each signal is (baseline, shift_at_full_severity, noise_sd, lo, hi). One
# severity scalar drives all of them, so the vitals move together the way they
# do in real decompensation instead of drifting independently -- which is also
# what makes the trailing rolling features informative.
VITALS = {
    "HR": (78.0, 46.0, 3.2, 35, 210),
    "SBP": (122.0, -34.0, 4.5, 55, 200),
    "DBP": (74.0, -20.0, 3.4, 30, 130),
    "Resp": (16.0, 12.0, 1.3, 6, 55),
    "O2Sat": (98.0, -7.0, 0.8, 65, 100),
    "Temp": (36.8, 1.9, 0.16, 34.5, 41.5),
}

LABS_4H = {
    "Lactate": (1.1, 4.6, 0.22, 0.2, 20),
    "WBC": (8.2, 11.0, 1.1, 0.5, 60),
    "Creatinine": (0.9, 1.6, 0.12, 0.2, 12),
    "Platelets": (238.0, -96.0, 14.0, 8, 700),
    "BUN": (15.0, 26.0, 2.4, 3, 160),
    "Glucose": (104.0, 52.0, 9.0, 40, 520),
    "Potassium": (4.1, 0.5, 0.16, 2.2, 7.5),
    "Hct": (37.0, -5.0, 1.3, 15, 60),
    "Hgb": (12.6, -1.9, 0.5, 5, 20),
}

LABS_12H = {"Bilirubin_total": (0.7, 2.4, 0.11, 0.1, 30)}

DECIMALS = {
    "Temp": 2, "Lactate": 2, "Creatinine": 2, "Potassium": 2,
    "Bilirubin_total": 2, "ShockIndex": 3,
}


def _draw(spec, severity: float, rng: random.Random) -> float:
    base, shift, sd, lo, hi = spec
    return min(hi, max(lo, base + shift * severity + sd * rng.gauss(0.0, 1.0)))


def _round(name: str, value: float) -> float:
    return round(value, DECIMALS.get(name, 1)) if DECIMALS.get(name, 1) > 0 else round(value)


def severity_at(hour: float, onset: Optional[float], steepness: float) -> float:
    """Logistic ramp, 0 -> 1, centred on ``onset``.

    Logistic rather than linear-from-a-standing-start: an abrupt ramp moves
    every feature in the same hour and the risk score snaps from 0 to 1 in one
    step, which reads as a bug. A curve is also the honest shape -- sepsis
    announces itself over hours of drift, and those drifting hours are exactly
    the lead time this system claims to buy.
    """
    if onset is None:
        return 0.0
    return 1.0 / (1.0 + math.exp(-steepness * (hour - onset)))


def build_stay(
    patient_id: str,
    hours: float,
    onset: Optional[float],
    steepness: float = 0.4,
    ceiling: float = 1.0,
    include_temp: bool = True,
    rng: Optional[random.Random] = None,
    now: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """Generate one stay at real device cadences, ending 'now'.

    Cadences mirror the stated bedside behaviour, which is the entire reason
    the backend has to resample onto an hourly grid:
      every  5 min  HR, O2Sat, SBP, DBP, MAP, Resp, Temp
      every 10 min  ShockIndex, PulsePressure
      every  4 h    Lactate, WBC, Creatinine, Platelets, BUN, Glucose, ...
      every 12 h    Bilirubin_total

    ``ceiling`` caps how far the patient deteriorates: 1.0 is full septic
    shock, ~0.35 is the slow-burn case that should sit in WATCH without firing.
    """
    rng = rng or random.Random()
    now = now or datetime.now(timezone.utc)
    start = now - timedelta(hours=hours)
    readings: List[Dict[str, Any]] = []

    minutes = int(hours * 60)
    for offset in range(0, minutes + 1, 5):
        hour = offset / 60.0
        sev = severity_at(hour, onset, steepness) * ceiling
        ts = (start + timedelta(minutes=offset)).isoformat().replace("+00:00", "Z")

        row: Dict[str, Any] = {"patient_id": patient_id, "timestamp": ts}
        drawn = {}
        for name, spec in VITALS.items():
            if name == "Temp" and not include_temp:
                continue
            value = _draw(spec, sev, rng)
            drawn[name] = value
            row[name] = _round(name, value)
        # MAP is derived, not measured independently -- keeping it consistent
        # with SBP/DBP matters because the model sees all three.
        row["MAP"] = _round("MAP", (drawn["SBP"] + 2 * drawn["DBP"]) / 3)
        readings.append(row)

        if offset % 10 == 0:
            readings.append({
                "patient_id": patient_id,
                "timestamp": ts,
                "ShockIndex": _round("ShockIndex", drawn["HR"] / max(1.0, drawn["SBP"])),
                # Clamped at 0: SBP and DBP carry independent noise, so an
                # extreme draw can invert them and the API rejects a negative
                # pulse pressure with a 422 that stalls the whole batch.
                "PulsePressure": _round("PulsePressure", max(0.0, drawn["SBP"] - drawn["DBP"])),
            })

    for lab_set, step_h in ((LABS_4H, 4), (LABS_12H, 12)):
        hour = 0.0
        while hour <= hours:
            sev = severity_at(hour, onset, steepness) * ceiling
            ts = (start + timedelta(hours=hour)).isoformat().replace("+00:00", "Z")
            row = {"patient_id": patient_id, "timestamp": ts}
            for name, spec in lab_set.items():
                row[name] = _round(name, _draw(spec, sev, rng))
            readings.append(row)
            hour += step_h

    readings.sort(key=lambda r: r["timestamp"])
    return readings


def build_demographics(rng: random.Random) -> Dict[str, Any]:
    """Static attributes, needed for feature parity with training."""
    return {
        "Age": int(min(96, max(19, round(64 + 13 * rng.gauss(0, 1))))),
        "Gender": rng.choice([0, 1]),
        "HospAdmTime": round(-min(120.0, max(0.2, abs(6 + 9 * rng.gauss(0, 1)))), 2),
    }


# --------------------------------------------------------------------------- #
# The ward                                                                     #
# --------------------------------------------------------------------------- #
# hours, onset, steepness, ceiling, include_temp, note
WARD = [
    ("septic-early",  30, 8,    0.40, 1.00, True,  "deteriorating since h+8 -- long lead time"),
    ("septic-late",   26, 20,   0.45, 1.00, True,  "deteriorating since h+20 -- recent crossing"),
    ("slow-burn",     28, 14,   0.25, 0.35, True,  "shallow drift -- should sit in WATCH"),
    ("stable-anna",   24, None, 0.40, 0.00, True,  "no deterioration"),
    ("stable-raj",    18, None, 0.40, 0.00, True,  "no deterioration, shorter stay"),
    ("just-admitted",  1, None, 0.40, 0.00, True,  "1 h only -- trips the history guard"),
    ("no-temp-feed",  27, 11,   0.40, 1.00, False, "septic, monitor sends no Temp"),
]


# --------------------------------------------------------------------------- #
# HTTP                                                                         #
# --------------------------------------------------------------------------- #
def _request(url: str, method: str, payload: Any = None) -> Any:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Accept", "application/json")
    if data:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as res:
        body = res.read().decode()
    return json.loads(body) if body else None


def _fail(message: str) -> None:
    print(f"\n  {message}", file=sys.stderr)
    sys.exit(1)


def _explain(exc: Exception, base: str) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        try:
            detail = json.loads(exc.read().decode()).get("detail")
        except Exception:
            detail = None
        return f"HTTP {exc.code} from the API: {detail or exc.reason}"
    if isinstance(exc, urllib.error.URLError):
        return (
            f"Could not reach the API at {base} ({exc.reason}).\n"
            "  Start it with:  make mongo   then   make api"
        )
    return str(exc)


def seed(base: str, clear: bool, seed_value: int) -> None:
    rng = random.Random(seed_value)
    now = datetime.now(timezone.utc)

    try:
        health = _request(f"{base}/health", "GET")
    except Exception as exc:
        _fail(_explain(exc, base))
    if not health.get("mongodb"):
        _fail(f"The API is up but MongoDB is not reachable ({base}/health says so). Run: make mongo")

    if clear:
        try:
            _request(f"{base}/api/patients?confirm=true", "DELETE")
            print("  cleared the board")
        except Exception as exc:
            _fail(_explain(exc, base))

    total = 0
    for name, hours, onset, steep, ceiling, with_temp, note in WARD:
        readings = build_stay(
            name, hours, onset, steep, ceiling, with_temp, rng=rng, now=now
        )
        try:
            _request(f"{base}/api/patients/{name}", "PUT", build_demographics(rng))
            for i in range(0, len(readings), BATCH_SIZE):
                _request(f"{base}/api/ingest/batch", "POST", readings[i:i + BATCH_SIZE])
        except Exception as exc:
            _fail(_explain(exc, base))
        total += len(readings)
        print(f"  {name:<14} {int(hours):>3} h  {len(readings):>5} readings   {note}")

    print(f"\n  {len(WARD)} patients, {total:,} readings ingested.")
    print("  Open http://localhost:5173 -- the rail is ordered by risk.")


def dry_run(path: str, seed_value: int) -> None:
    """Generate the cohort to a file instead of posting it.

    Lets the generator be checked -- value ranges, cadences, feature-matrix
    width -- without a running API or a database.
    """
    rng = random.Random(seed_value)
    now = datetime.now(timezone.utc)
    out = {
        "generated_at": now.isoformat(),
        "patients": [
            {
                "patient_id": name,
                "note": note,
                "attributes": build_demographics(rng),
                "readings": build_stay(
                    name, hours, onset, steep, ceiling, with_temp, rng=rng, now=now
                ),
            }
            for name, hours, onset, steep, ceiling, with_temp, note in WARD
        ],
    }
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    counts = {p["patient_id"]: len(p["readings"]) for p in out["patients"]}
    print(f"  wrote {path}")
    for pid, n in counts.items():
        print(f"  {pid:<14} {n:>5} readings")
    print(f"  total {sum(counts.values()):,}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Seed the sepsis API with a synthetic ICU ward.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--url", default=DEFAULT_URL, help=f"API base URL (default {DEFAULT_URL})")
    parser.add_argument("--clear", action="store_true", help="Delete existing patients first")
    parser.add_argument("--seed", type=int, default=7, help="RNG seed, for reproducible demos")
    parser.add_argument("--dry-run", metavar="FILE", help="Write the cohort to FILE, post nothing")
    args = parser.parse_args()

    if args.dry_run:
        dry_run(args.dry_run, args.seed)
    else:
        # flush: stderr is unbuffered, so without this the failure message
        # prints above the banner it is supposed to follow.
        print(f"\n  Seeding {args.url}\n", flush=True)
        seed(args.url.rstrip("/"), args.clear, args.seed)


if __name__ == "__main__":
    main()
