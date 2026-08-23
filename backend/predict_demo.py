#!/usr/bin/env python3
"""End-to-end demo: generate synthetic patients, score them, print the result.

This is the whole pipeline in one command:

    synthetic stays  ->  POST /api/ingest/batch  ->  GET /api/dashboard
       (generate)              (store)              (LightGBM scores them)

and it prints the model's predictions as a table so you can *see* the ML output
in the terminal. The patients are left on the board, so the React dashboard at
http://localhost:5173 shows the same scored ward within one poll (~15 s).

Unlike ``seed.py`` -- which posts a fixed, hand-tuned cohort so every UI state
is on screen -- this draws a *random* severity ceiling and onset per patient, so
the board lands across the risk range instead of every deteriorating admission
pegging at 1.00. It reuses seed.py's physiology so the two stay in step.

Standard library only, on purpose: the client needs no venv and no packages.
The heavy lifting (LightGBM) happens inside the API, on the machine that trained
the model -- this script only talks HTTP to it.

    python predict_demo.py                    6 deteriorating + 2 stable
    python predict_demo.py --n 10 --stable 3  a bigger, custom ward
    python predict_demo.py --clear            wipe the board first
    python predict_demo.py --seed 42          reproducible cohort
    python predict_demo.py --dry-run out.json generate only, no API/model
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

# Reuse the exact physiology and HTTP helpers the seeder uses, so this script
# and seed.py can never drift apart in how they synthesise a stay.
from seed import (
    BATCH_SIZE,
    DEFAULT_URL,
    TIMEOUT_S,
    _explain,
    _request,
    build_demographics,
    build_stay,
)

# Random deterioration is drawn inside these ranges. The ceiling is the key
# knob: it caps how far a patient decompensates, and drawing it per patient is
# what spreads the board out. 1.0 is full septic shock; ~0.4 tops out at a
# mildly abnormal "watch" level. Mirrors the frontend simulator's [0.4, 1.0].
CEILING_RANGE = (0.40, 1.00)
ONSET_RANGE = (8, 20)   # hours into the stay before deterioration begins
STAY_HOURS = 26


def _make_cohort(
    n_deteriorating: int, n_stable: int, rng: random.Random, now: datetime
) -> List[Dict[str, Any]]:
    """Build a varied ward: each deteriorating patient gets its own ceiling."""
    cohort: List[Dict[str, Any]] = []

    for i in range(n_deteriorating):
        ceiling = round(rng.uniform(*CEILING_RANGE), 2)
        onset = rng.randint(*ONSET_RANGE)
        pid = f"SIM-{i + 1:02d}"
        cohort.append({
            "patient_id": pid,
            "display_name": f"Deteriorating · {i + 1:02d}",
            "bed": f"ICU-{i + 1:02d}",
            "readings": build_stay(
                pid, STAY_HOURS, onset, steepness=0.4, ceiling=ceiling,
                include_temp=True, rng=rng, now=now,
            ),
            "note": f"onset h+{onset}, ceiling {ceiling:.2f}",
        })

    for j in range(n_stable):
        idx = n_deteriorating + j + 1
        pid = f"SIM-{idx:02d}"
        cohort.append({
            "patient_id": pid,
            "display_name": f"Stable · {idx:02d}",
            "bed": f"ICU-{idx:02d}",
            "readings": build_stay(
                pid, STAY_HOURS, onset=None, ceiling=0.0,
                include_temp=True, rng=rng, now=now,
            ),
            "note": "no deterioration",
        })

    return cohort


# --------------------------------------------------------------------------- #
# Report                                                                       #
# --------------------------------------------------------------------------- #
def _fmt_lead(patient: Dict[str, Any]) -> str:
    lead = patient.get("leadTimeHours")
    return f"{lead}h" if isinstance(lead, (int, float)) else "--"


def _print_predictions(dashboard: Dict[str, Any]) -> None:
    """Pretty-print the model output returned by GET /api/dashboard."""
    patients = dashboard.get("patients", [])
    # Highest risk first -- the triage order a clinician would want.
    patients.sort(key=lambda p: (p.get("risk") or {}).get("score", -1), reverse=True)

    header = (
        f"{'PATIENT':<18}{'RISK':>6}{'LEVEL':>11}{'VERDICT':>14}"
        f"{'LEAD':>7}{'FEATURES':>12}"
    )
    print("\n  " + header)
    print("  " + "-" * len(header))
    for p in patients:
        risk = p.get("risk") or {}
        score = risk.get("score")
        score_str = f"{score:>4}" if isinstance(score, (int, float)) else "  --"
        feats = f"{p.get('featuresObserved', 0)}/{p.get('nFeatures', 0)}"
        print(
            f"  {str(p.get('name', p.get('id', '?')))[:17]:<18}"
            f"{score_str:>6}{str(risk.get('level', '--')):>11}"
            f"{str(p.get('verdict', '--')):>14}{_fmt_lead(p):>7}{feats:>12}"
        )

    print("  " + "-" * len(header))
    model = dashboard.get("modelName") or "?"
    horizon = dashboard.get("predictionHorizonHours")
    thr = dashboard.get("threshold")
    horizon_str = f"{horizon} h" if horizon is not None else "?"
    thr_str = f"{thr:.2f}" if isinstance(thr, (int, float)) else "?"
    print(
        f"\n  model: {model}   alert threshold: {thr_str}   "
        f"prediction horizon: {horizon_str}"
    )
    notice = dashboard.get("notice")
    if notice:
        print(f"  {notice}")


# --------------------------------------------------------------------------- #
# Run                                                                          #
# --------------------------------------------------------------------------- #
def _fail(message: str) -> None:
    print(f"\n  {message}", file=sys.stderr)
    sys.exit(1)


def run(base: str, n_det: int, n_stable: int, clear: bool, seed_value: Optional[int]) -> None:
    rng = random.Random(seed_value)  # None -> fresh variety each run
    now = datetime.now(timezone.utc)

    # 1) The API (and behind it, MongoDB) must be up -- the model lives there.
    try:
        health = _request(f"{base}/health", "GET")
    except Exception as exc:
        _fail(_explain(exc, base))
    if not health.get("mongodb"):
        _fail(f"The API is up but MongoDB is not reachable. Run: make mongo")

    if clear:
        try:
            _request(f"{base}/api/patients?confirm=true", "DELETE")
            print("  cleared the board")
        except Exception as exc:
            _fail(_explain(exc, base))

    # 2) Generate + ingest.
    cohort = _make_cohort(n_det, n_stable, rng, now)
    total = 0
    for patient in cohort:
        pid = patient["patient_id"]
        readings = patient["readings"]
        try:
            _request(f"{base}/api/patients/{pid}", "PUT", {
                **build_demographics(rng),
                "display_name": patient["display_name"],
                "bed": patient["bed"],
            })
            for i in range(0, len(readings), BATCH_SIZE):
                _request(f"{base}/api/ingest/batch", "POST", readings[i:i + BATCH_SIZE])
        except Exception as exc:
            _fail(_explain(exc, base))
        total += len(readings)
        print(f"  {pid:<8} {len(readings):>5} readings   {patient['note']}")

    print(f"\n  {len(cohort)} patients, {total:,} readings ingested.")

    # 3) Predict -- one call scores the whole ward with the ML model.
    try:
        dashboard = _request(f"{base}/api/dashboard", "GET")
    except Exception as exc:
        _fail(_explain(exc, base))
    _print_predictions(dashboard)
    print("\n  Open http://localhost:5173 -- the board shows the same scores.\n")


def dry_run(path: str, n_det: int, n_stable: int, seed_value: Optional[int]) -> None:
    """Generate the cohort to a file without an API or a model.

    Lets the generator (and the spread of severity ceilings) be checked in an
    environment that has no LightGBM and no database.
    """
    rng = random.Random(seed_value)
    now = datetime.now(timezone.utc)
    cohort = _make_cohort(n_det, n_stable, rng, now)
    out = {
        "generated_at": now.isoformat(),
        "patients": [
            {
                "patient_id": p["patient_id"],
                "display_name": p["display_name"],
                "note": p["note"],
                "n_readings": len(p["readings"]),
                "readings": p["readings"],
            }
            for p in cohort
        ],
    }
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"  wrote {path}")
    for p in cohort:
        print(f"  {p['patient_id']:<8} {len(p['readings']):>5} readings   {p['note']}")
    print(f"  total {sum(len(p['readings']) for p in cohort):,}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic patients, score them with the ML model, print the result.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--url", default=DEFAULT_URL, help=f"API base URL (default {DEFAULT_URL})")
    parser.add_argument("--n", type=int, default=6, help="Number of deteriorating patients (default 6)")
    parser.add_argument("--stable", type=int, default=2, help="Number of stable patients (default 2)")
    parser.add_argument("--clear", action="store_true", help="Delete existing patients first")
    parser.add_argument("--seed", type=int, default=None, help="RNG seed for a reproducible cohort")
    parser.add_argument("--dry-run", metavar="FILE", help="Write the cohort to FILE, post nothing")
    args = parser.parse_args()

    if args.n < 0 or args.stable < 0 or (args.n + args.stable) == 0:
        _fail("Nothing to generate: --n and --stable cannot both be 0.")

    if args.dry_run:
        dry_run(args.dry_run, args.n, args.stable, args.seed)
    else:
        print(f"\n  Generating {args.n} deteriorating + {args.stable} stable -> {args.url}\n", flush=True)
        run(args.url.rstrip("/"), args.n, args.stable, args.clear, args.seed)


if __name__ == "__main__":
    main()
