"""Bedside clinical scoring and presentation helpers.

Pure functions over plain numbers -- no FastAPI, no Motor, no model. Kept
separate from ``api/main.py`` for the same reason ``api/resampling.py`` is:
these are the rules a clinician would challenge first, so they need to be
readable and unit-testable without standing up a database.

What lives here
---------------
* :func:`news2`  -- National Early Warning Score 2 (Royal College of Physicians)
* :func:`qsofa`  -- quick SOFA (Sepsis-3)
* :func:`risk_band` / :func:`lab_status` -- the banding the dashboard colours by
* :func:`humanise_feature` -- model feature names -> clinician-readable phrases

Honesty rule applied throughout: a component we did not measure is reported as
*unavailable*, never as normal. NEWS2 treats "Alert" consciousness as 0 points,
so silently defaulting an unmeasured level of consciousness to Alert would
understate the score on exactly the patients who are deteriorating. Every score
therefore carries the list of components it could not evaluate, and its own
reduced maximum.

References
----------
1. RCP, National Early Warning Score (NEWS) 2:
   https://www.rcp.ac.uk/resources/national-early-warning-score-news-2/
2. Singer et al., Sepsis-3 consensus definitions (qSOFA):
   https://pmc.ncbi.nlm.nih.gov/articles/PMC4968574/
3. Surviving Sepsis Campaign adult guidelines (lactate thresholds):
   https://sccm.org/survivingsepsiscampaign/guidelines-and-resources/surviving-sepsis-campaign-adult-guidelines

Not a medical device. These scores are reproduced for interface demonstration
and must not be used for clinical decisions.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

__all__ = [
    "ClinicalScore",
    "news2",
    "qsofa",
    "risk_band",
    "risk_score_0_100",
    "lab_status",
    "LAB_DISPLAY",
    "humanise_feature",
    "display_name",
]


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #
def _num(value: Any) -> Optional[float]:
    """Coerce to float, mapping None/NaN/non-numeric to None.

    Every input here arrives from a resampled pandas row, so NaN is the normal
    way "not observed this hour" shows up -- and ``float('nan')`` compares
    false against every threshold, which would silently score it as 0 points.
    """
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(out) or math.isinf(out) else out


def _band(value: float, bands: Tuple[Tuple[Optional[float], int], ...]) -> int:
    """First matching upper-bound band. ``None`` upper bound = open-ended."""
    for upper, points in bands:
        if upper is None or value <= upper:
            return points
    return bands[-1][1]


@dataclass
class ClinicalScore:
    """A bedside score plus an audit trail of how it was reached."""

    name: str
    total: int
    max_possible: int
    components: Dict[str, int] = field(default_factory=dict)
    unavailable: List[str] = field(default_factory=list)

    @property
    def partial(self) -> bool:
        """True when at least one component could not be evaluated."""
        return bool(self.unavailable)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "total": self.total,
            "maxPossible": self.max_possible,
            "components": self.components,
            "unavailable": self.unavailable,
            "partial": self.partial,
        }


# --------------------------------------------------------------------------- #
# NEWS2                                                                        #
# --------------------------------------------------------------------------- #
# Royal College of Physicians NEWS2, SpO2 Scale 1. Each tuple is
# (inclusive upper bound, points), evaluated in order; None = no upper bound.
_NEWS2_RESP = ((8, 3), (11, 1), (20, 0), (24, 2), (None, 3))
_NEWS2_SPO2 = ((91, 3), (93, 2), (95, 1), (None, 0))
_NEWS2_SBP = ((90, 3), (100, 2), (110, 1), (219, 0), (None, 3))
_NEWS2_HR = ((40, 3), (50, 1), (90, 0), (110, 1), (130, 2), (None, 3))
_NEWS2_TEMP = ((35.0, 3), (36.0, 1), (38.0, 0), (39.0, 1), (None, 2))

#: Points contributed by each NEWS2 component at its maximum.
_NEWS2_MAX = {
    "respiratoryRate": 3, "spo2": 3, "oxygenSupport": 2,
    "systolicBloodPressure": 3, "heartRate": 3, "consciousness": 3,
    "temperature": 3,
}


def news2(
    *,
    respiratory_rate: Any = None,
    spo2: Any = None,
    on_supplemental_oxygen: Optional[bool] = None,
    systolic_bp: Any = None,
    heart_rate: Any = None,
    temperature: Any = None,
    consciousness: Optional[str] = None,
) -> ClinicalScore:
    """National Early Warning Score 2 from the six physiological parameters.

    Uses SpO2 Scale 1 (the default; Scale 2 applies only to patients with
    known hypercapnic respiratory failure and a prescribed 88-92% target,
    which is not something this feed tells us).

    ``consciousness`` is the ACVPU level -- "Alert" scores 0, anything else
    ("Confused", "Voice", "Pain", "Unresponsive") scores 3. Pass ``None`` when
    it was not assessed and it is reported as unavailable rather than as Alert.

    A total of 5+ normally triggers an urgent clinical review and 7+ an
    emergency response; a single component scoring 3 also warrants review even
    when the total is low, which is why :attr:`ClinicalScore.components` is
    returned alongside the sum.
    """
    components: Dict[str, int] = {}
    unavailable: List[str] = []

    def add(key: str, value: Optional[float], bands) -> None:
        if value is None:
            unavailable.append(key)
        else:
            components[key] = _band(value, bands)

    add("respiratoryRate", _num(respiratory_rate), _NEWS2_RESP)
    add("spo2", _num(spo2), _NEWS2_SPO2)
    add("systolicBloodPressure", _num(systolic_bp), _NEWS2_SBP)
    add("heartRate", _num(heart_rate), _NEWS2_HR)
    add("temperature", _num(temperature), _NEWS2_TEMP)

    if on_supplemental_oxygen is None:
        unavailable.append("oxygenSupport")
    else:
        components["oxygenSupport"] = 2 if on_supplemental_oxygen else 0

    if consciousness is None:
        unavailable.append("consciousness")
    else:
        components["consciousness"] = 0 if consciousness.strip().lower() == "alert" else 3

    return ClinicalScore(
        name="NEWS2",
        total=sum(components.values()),
        max_possible=sum(_NEWS2_MAX[k] for k in components),
        components=components,
        unavailable=unavailable,
    )


# --------------------------------------------------------------------------- #
# qSOFA                                                                        #
# --------------------------------------------------------------------------- #
def qsofa(
    *,
    respiratory_rate: Any = None,
    systolic_bp: Any = None,
    altered_mentation: Optional[bool] = None,
) -> ClinicalScore:
    """quick SOFA: three bedside criteria, one point each (Sepsis-3).

    Respiratory rate >= 22/min, systolic blood pressure <= 100 mmHg, and
    altered mentation (GCS < 15). A total of 2 or more identifies patients with
    suspected infection who are at greater risk of a poor outcome.

    Mentation is not in this ingestion feed, so it is normally reported
    unavailable and the maximum drops to 2 -- worth stating plainly, because a
    qSOFA of 2 out of a possible 2 is a different claim from 2 out of 3.
    """
    components: Dict[str, int] = {}
    unavailable: List[str] = []

    rr = _num(respiratory_rate)
    if rr is None:
        unavailable.append("respiratoryRate")
    else:
        components["respiratoryRate"] = 1 if rr >= 22 else 0

    sbp = _num(systolic_bp)
    if sbp is None:
        unavailable.append("systolicBloodPressure")
    else:
        components["systolicBloodPressure"] = 1 if sbp <= 100 else 0

    if altered_mentation is None:
        unavailable.append("mentation")
    else:
        components["mentation"] = 1 if altered_mentation else 0

    return ClinicalScore(
        name="qSOFA",
        total=sum(components.values()),
        max_possible=len(components),
        components=components,
        unavailable=unavailable,
    )


# --------------------------------------------------------------------------- #
# Model risk -> the four bands the dashboard colours by                        #
# --------------------------------------------------------------------------- #
def risk_band(risk: float, threshold: float, critical: float = 0.60) -> str:
    """Map a model probability onto Low / Moderate / High / Critical.

    Only one of these boundaries is validated: ``threshold`` (default 0.15) is
    the 0.95-sensitivity operating point from the offline sweep, and it is what
    separates "alert" from "no alert". The Low/Moderate split at half the
    threshold and the High/Critical split at ``critical`` exist because the
    interface has four colour tones to fill; they are presentation bands, not
    second and third clinical cutoffs. Say so if anyone asks what 0.60 means.
    """
    if risk >= critical:
        return "Critical"
    if risk >= threshold:
        return "High"
    if risk >= threshold / 2:
        return "Moderate"
    return "Low"


def risk_score_0_100(risk: float) -> int:
    """The model probability as a 0-100 integer, for display only.

    A plain rescaling, deliberately: inventing a weighted composite index here
    would make the number impossible to trace back to the model output.
    """
    return int(round(max(0.0, min(1.0, risk)) * 100))


# --------------------------------------------------------------------------- #
# Laboratory result banding                                                    #
# --------------------------------------------------------------------------- #
#: field -> (display name, unit, decimals). Order sets the dashboard's lab list.
LAB_DISPLAY: Dict[str, Tuple[str, str, int]] = {
    "Lactate": ("Lactate", "mmol/L", 1),
    "WBC": ("WBC count", "×10⁹/L", 1),
    "Creatinine": ("Creatinine", "mg/dL", 2),
    "Platelets": ("Platelets", "×10⁹/L", 0),
    "Bilirubin_total": ("Bilirubin", "mg/dL", 2),
    "BUN": ("BUN", "mg/dL", 0),
    "Glucose": ("Glucose", "mg/dL", 0),
    "Potassium": ("Potassium", "mmol/L", 1),
    "Hct": ("Haematocrit", "%", 1),
    "Hgb": ("Haemoglobin", "g/dL", 1),
}

# field -> (normal low, normal high, critical low, critical high). Outside the
# normal range is "attention"; at/beyond a critical bound it is "critical".
# None means that direction is not flagged (low platelets matter, high ones
# much less so in this context).
_LAB_RANGES: Dict[str, Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]] = {
    "Lactate":         (None, 2.0,  None, 4.0),
    "WBC":             (4.0,  11.0, 2.0,  20.0),
    "Creatinine":      (None, 1.2,  None, 2.0),
    "Platelets":       (150,  None, 100,  None),
    "Bilirubin_total": (None, 1.2,  None, 2.0),
    "BUN":             (7,    20,   None, 40),
    "Glucose":         (70,   140,  54,   200),
    "Potassium":       (3.5,  5.0,  3.0,  6.0),
    "Hct":             (36,   50,   30,   None),
    "Hgb":             (12,   17,   10,   None),
}


def lab_status(field_name: str, value: Any) -> str:
    """Band one lab result as ``normal`` / ``attention`` / ``critical``.

    Adult reference intervals; lactate follows the Surviving Sepsis thresholds
    (>2 mmol/L notable, >=4 mmol/L marks tissue hypoperfusion). Unknown fields
    and unparseable values fall back to ``normal`` so the UI never colours a
    value it does not actually understand.
    """
    v = _num(value)
    ranges = _LAB_RANGES.get(field_name)
    if v is None or ranges is None:
        return "normal"
    low, high, crit_low, crit_high = ranges
    if crit_low is not None and v <= crit_low:
        return "critical"
    if crit_high is not None and v >= crit_high:
        return "critical"
    if low is not None and v < low:
        return "attention"
    if high is not None and v > high:
        return "attention"
    return "normal"


# --------------------------------------------------------------------------- #
# Model feature names -> readable clinical phrases                              #
# --------------------------------------------------------------------------- #
_SIGNAL_LABELS: Dict[str, str] = {
    "HR": "Heart rate", "O2Sat": "Oxygen saturation", "Temp": "Temperature",
    "SBP": "Systolic pressure", "DBP": "Diastolic pressure",
    "MAP": "Mean arterial pressure", "Resp": "Respiratory rate",
    "ShockIndex": "Shock index", "PulsePressure": "Pulse pressure",
    "Lactate": "Lactate", "WBC": "WBC count", "Creatinine": "Creatinine",
    "Platelets": "Platelets", "Bilirubin_total": "Bilirubin", "BUN": "BUN",
    "Glucose": "Glucose", "Potassium": "Potassium", "Hct": "Haematocrit",
    "Hgb": "Haemoglobin", "Age": "Age", "Gender": "Sex",
    "HospAdmTime": "Pre-ICU hospital time", "ICULOS": "Hours in ICU",
    "hour": "Hours in ICU", "qsofa_score": "qSOFA", "sirs_score": "SIRS",
    "news2_score": "NEWS2",
}

_AGG_LABELS = {
    "mean": "mean", "std": "variability", "min": "minimum", "max": "peak",
    "median": "median", "sum": "total", "last": "latest",
}

_SUFFIX_RE = re.compile(r"^(?P<base>.+?)_(?:roll(?P<w>\d+)_(?P<agg>\w+)|(?P<kind>delta|slope|missing|ffill_age)(?:(?P<dw>\d+))?)$")


def humanise_feature(name: str) -> str:
    """Turn ``Temp_roll12_std`` into ``Temperature variability (12 h)``.

    The dashboard shows contributing indicators to a clinician, and raw column
    names leak the implementation. Anything unrecognised is returned with
    underscores softened rather than dropped, so a new feature degrades to
    something merely ugly instead of disappearing.
    """
    m = _SUFFIX_RE.match(name)
    if not m:
        return _SIGNAL_LABELS.get(name, name.replace("_", " "))

    base = m.group("base")
    label = _SIGNAL_LABELS.get(base, base.replace("_", " "))
    if m.group("agg"):
        agg = _AGG_LABELS.get(m.group("agg"), m.group("agg"))
        return f"{label} {agg} ({m.group('w')} h)"

    kind = m.group("kind")
    window = m.group("dw")
    if kind == "delta":
        return f"{label} change" + (f" over {window} h" if window else "")
    if kind == "slope":
        return f"{label} trend" + (f" over {window} h" if window else "")
    if kind == "missing":
        return f"{label} not measured"
    if kind == "ffill_age":
        return f"{label} sample age"
    return label


def display_name(patient_id: str) -> str:
    """A readable label derived from the id -- never an invented person.

    ``septic-early`` becomes ``Septic Early``. Real deployments should send a
    proper display name via ``PUT /api/patients/{id}``; this is the fallback,
    and it is intentionally obvious that it came from the identifier rather
    than looking like a name on a wristband.
    """
    cleaned = re.sub(r"[_\-.]+", " ", patient_id).strip()
    if not cleaned:
        return patient_id
    return " ".join(w if w.isupper() else w.capitalize() for w in cleaned.split())
