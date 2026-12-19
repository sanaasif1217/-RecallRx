"""Offline evaluation that runs anywhere (no FAISS/model/network).

Run: python3 tests/eval_offline.py
Prints measured results used in README Evaluation section.
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from modules.backend import (best_supporting_sentence, filter_chunks,
                             mcqs_to_case, sanitize_citations)
from modules.logic import calibration, classify_zone

results = {}

# 1. Zone classification: all 6 confidence x correctness combos
expected = {("Sure", True): "Solid", ("Sure", False): "Danger",
            ("Not sure", True): "Lucky", ("Guess", True): "Lucky",
            ("Not sure", False): "Gap", ("Guess", False): "Gap"}
ok = sum(classify_zone(c, r) == z for (c, r), z in expected.items())
results["zone_classification"] = f"{ok}/{len(expected)} correct"

# 2. Calibration math on a fixed synthetic set (10 attempts)
rows = ([{"confidence": "Sure", "correct": True, "concept": "A"}] * 4
        + [{"confidence": "Sure", "correct": False, "concept": "A"}] * 2
        + [{"confidence": "Not sure", "correct": True, "concept": "B"}] * 2
        + [{"confidence": "Guess", "correct": False, "concept": "B"}] * 2)
overall, _ = calibration(rows)
results["calibration_synthetic"] = (
    f"n={overall['n']} confidence={overall['confidence']:.3f} "
    f"accuracy={overall['accuracy']:.3f} gap={overall['gap']:+.3f} "
    "(hand-checked: conf 0.700, acc 0.600, gap +0.100)")

# 3. Citation sanitizer: invented pages stripped, retrieved kept
cases = [("A (PDF p. 10) B (PDF p. 99)", [10], "A (PDF p. 10) B"),
         ("X (PDF p. 5)", [5, 6], "X (PDF p. 5)"),
         ("Y (PDF p. 7)", [], "Y")]
ok = sum(sanitize_citations(t, p) == e for t, p, e in cases)
results["citation_sanitizer"] = f"{ok}/{len(cases)} cases correct"

# 4. Retrieval filter on synthetic hits (low-score/TOC/dup removed)
hits = [
    {"score": 0.9, "page": 10, "text": "Insulin deficiency causes hyperglycemia and ketone formation in diabetes."},
    {"score": 0.88, "page": 10, "text": "Insulin deficiency causes hyperglycemia and ketone formation in diabetes mellitus."},
    {"score": 0.1, "page": 11, "text": "Unrelated low score passage about bone tumors."},
    {"score": 0.8, "page": 12, "text": "Chapter 4 ......... 112"},
    {"score": 0.7, "page": 13, "text": "Fluid resuscitation restores perfusion in diabetic ketoacidosis."},
]
kept = filter_chunks(hits, top_k=6, min_score=0.25)
results["retrieval_filter_synthetic"] = (
    f"kept pages {[k['page'] for k in kept]} of 5 synthetic hits "
    "(low-score, TOC and near-duplicate removed)")

# 5. Supporting sentence is verbatim from a retrieved chunk
sup = best_supporting_sentence(hits, "IV fluids first",
                               "fluid resuscitation restores perfusion")
verbatim = sup and any(sup["quote"] in h["text"] for h in hits)
results["supporting_sentence"] = (
    f"page {sup['page']}, verbatim in source chunk: {bool(verbatim)}")

# 6. Golden demo case loads and plays through zones
golden = json.load(open(os.path.join(os.path.dirname(__file__), "..",
                                     "data", "golden_case.json")))
steps = golden["steps"] if isinstance(golden, dict) else []
results["golden_case"] = f"{len(steps)} steps, is_demo={golden.get('is_demo')}"

for k, v in results.items():
    print(f"{k}: {v}")
