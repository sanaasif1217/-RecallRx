"""RecallRx pure logic: zones, calibration, red-flag vitals, handover.

No Streamlit, no network — unit-testable anywhere.
Confidence levels are kept distinct in the data (Sure / Not sure / Guess)
even where two of them share a zone.
"""
from __future__ import annotations

# One clear mapping, used by calibration, UI help text and README:
# Sure = 90% stated confidence, Not sure = 55%, Guess = 25%.
# Gap = mean stated confidence - accuracy (positive = overconfident).
CONFIDENCE_SCORE = {"Sure": 0.90, "Not sure": 0.55, "Guess": 0.25}


def classify_zone(confidence: str, correct: bool) -> str:
    """Four zones. Not sure and Guess stay distinct in stored data."""
    if confidence == "Sure":
        return "Solid" if correct else "Danger"
    if confidence in ("Not sure", "Guess"):
        return "Lucky" if correct else "Gap"
    raise ValueError(f"Unknown confidence: {confidence!r}")


def calibration(attempts):
    """attempts: iterable of dicts with confidence + correct (+ concept).

    Returns overall dict and per-concept list sorted by gap (worst first).
    Gap = mean stated confidence - accuracy. Positive = overconfident.
    """
    rows = list(attempts)
    if not rows:
        return {"n": 0, "confidence": 0.0, "accuracy": 0.0, "gap": 0.0}, []
    conf = sum(CONFIDENCE_SCORE[a["confidence"]] for a in rows) / len(rows)
    acc = sum(1 for a in rows if a["correct"]) / len(rows)
    overall = {"n": len(rows), "confidence": conf, "accuracy": acc, "gap": conf - acc}
    by_concept = {}
    for a in rows:
        by_concept.setdefault(a.get("concept", "General"), []).append(a)
    per = []
    for concept, rs in by_concept.items():
        c = sum(CONFIDENCE_SCORE[a["confidence"]] for a in rs) / len(rs)
        ac = sum(1 for a in rs if a["correct"]) / len(rs)
        zones = [classify_zone(a["confidence"], a["correct"]) for a in rs]
        per.append({
            "concept": concept, "n": len(rs), "confidence": c, "accuracy": ac,
            "gap": c - ac, "danger_count": zones.count("Danger"),
            "last_zone": zones[-1],
        })
    per.sort(key=lambda r: -r["gap"])
    return overall, per


# --- Red-flag vitals (TriageBoost-style rule layer, display only) ---
# These flag fictional case vitals for teaching. They never make a
# clinical decision about a real patient.
RED_FLAG_RULES = [
    ("spo2", lambda v: v < 90, "SpO2 below 90%"),
    ("hr", lambda v: v > 150 or v < 40, "Critical heart rate"),
    ("systolic_bp", lambda v: v < 90, "Systolic BP below 90"),
    ("rr", lambda v: v > 30 or v < 8, "Critical respiratory rate"),
    ("temp_c", lambda v: v > 39.5, "High fever"),
    ("glucose", lambda v: v >= 400 or v < 60, "Extreme glucose"),
]


def red_flags(vitals: dict):
    """Return list of (field, message) for breached thresholds."""
    out = []
    for field, rule, message in RED_FLAG_RULES:
        value = (vitals or {}).get(field)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and rule(value):
            out.append((field, message))
    return out


def handover_summary(attempts, cases_done: int) -> str:
    """Shift-handover style summary built ONLY from session data."""
    rows = list(attempts)
    if not rows:
        return ("Shift handover: no cases attempted yet this session. "
                "Start a 3 AM Call case to build your revision summary.")
    zones = [classify_zone(a["confidence"], a["correct"]) for a in rows]
    danger = [a for a, z in zip(rows, zones) if z == "Danger"]
    gap = [a for a, z in zip(rows, zones) if z == "Gap"]
    overall, per = calibration(rows)
    revise = []
    for a in danger + gap:
        c = a.get("concept", "General")
        if c not in revise:
            revise.append(c)
    def _plural(n, word):
        return f"{n} {word if n == 1 else word + 's'}"

    lines = [
        f"Shift handover: {_plural(cases_done, 'case')} completed, "
        f"{_plural(len(rows), 'question')} answered.",
        f"🚨 Sure but wrong: {len(danger)} — revise these first. "
        f"📚 Still learning: {len(gap)}. "
        f"✅ Confident and correct: {zones.count('Solid')}. "
        f"🍀 Guessed right: {zones.count('Lucky')}.",
        f"Calibration gap: {overall['gap'] * 100:+.0f}% "
        f"(you felt {overall['confidence'] * 100:.0f}% sure, "
        f"you were {overall['accuracy'] * 100:.0f}% right).",
    ]
    if revise:
        lines.append("Revise tomorrow first: " + ", ".join(revise[:5]) + ".")
    else:
        lines.append("Nothing urgent to revise — keep the streak going.")
    return " ".join(lines)
