"""Run: python3 tests/test_logic.py  (no Streamlit needed)"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from modules.logic import calibration, classify_zone, handover_summary, red_flags

# Zones — four, Not sure / Guess distinct in data, same Gap/Lucky zone
assert classify_zone("Sure", True) == "Solid"
assert classify_zone("Sure", False) == "Danger"
assert classify_zone("Not sure", True) == "Lucky"
assert classify_zone("Guess", True) == "Lucky"
assert classify_zone("Not sure", False) == "Gap"
assert classify_zone("Guess", False) == "Gap"
try:
    classify_zone("Maybe", True)
    raise AssertionError("bad confidence accepted")
except ValueError:
    pass

# Calibration: sure+wrong and guess+right => conf .575, acc .5, gap +.075
rows = [
    {"confidence": "Sure", "correct": False, "concept": "Fluids in DKA"},
    {"confidence": "Guess", "correct": True, "concept": "Sepsis"},
]
overall, per = calibration(rows)
assert overall["n"] == 2
assert abs(overall["confidence"] - 0.575) < 1e-9, overall
assert abs(overall["accuracy"] - 0.5) < 1e-9
assert abs(overall["gap"] - 0.075) < 1e-9
assert per[0]["concept"] == "Fluids in DKA" and per[0]["danger_count"] == 1
assert calibration([])[0]["n"] == 0

# Red flags: DKA demo vitals flag glucose only (BP 90 is not < 90)
flags = dict(red_flags({"hr": 112, "systolic_bp": 90, "glucose": 480, "spo2": 97}))
assert "glucose" in flags and "systolic_bp" not in flags, flags
flags = dict(red_flags({"spo2": 88, "hr": 160, "systolic_bp": 80, "rr": 34, "temp_c": 40.1}))
assert set(flags) == {"spo2", "hr", "systolic_bp", "rr", "temp_c"}, flags
assert red_flags({}) == [] and red_flags(None) == []

# Handover uses only session data
text = handover_summary(rows, cases_done=1)
assert "Danger Zone hits (sure but wrong): 1" in text, text
assert "Fluids in DKA" in text
assert "no cases attempted" in handover_summary([], 0)

# bool is not a vital sign
assert red_flags({"glucose": True, "spo2": False}) == []

print("all tests passed")
