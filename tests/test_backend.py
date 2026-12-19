"""Backend pure-helper tests — no faiss / model download / network.

Run: python3 tests/test_backend.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from modules.backend import (  # noqa: E402
    best_supporting_sentence, filter_chunks, get_groq_key, is_toc_noise,
    mcqs_to_case, mcqs_to_csv, normalize_page_ref, parse_json_array,
    sanitize_citations,
)


def main():
    # is_toc_noise (Abdul's TOC filter)
    assert is_toc_noise("Chapter 4 ......... 112")
    assert is_toc_noise("Contents · · · 5")
    assert not is_toc_noise("Diabetic ketoacidosis is a complication.")

    # parse_json_array tolerates fences and prose
    assert parse_json_array('[{"a": 1}]') == [{"a": 1}]
    assert parse_json_array('```json\n[{"a": 1}]\n```') == [{"a": 1}]
    assert parse_json_array('Here you go: [{"a": 1}] done') == [{"a": 1}]
    assert parse_json_array('{"a": 1}') == []
    assert parse_json_array("not json") == []
    assert parse_json_array("") == []
    assert parse_json_array(None) == []

    # normalize_page_ref
    assert normalize_page_ref(1247) == 1247
    assert normalize_page_ref("1247") == 1247
    assert normalize_page_ref("p. 1247") == 1247
    assert normalize_page_ref("(PDF p. 1247)") == 1247
    assert normalize_page_ref("") is None
    assert normalize_page_ref(None) is None

    # mcqs_to_csv — Abdul's exact columns
    mcqs = [{"question": "Q1?", "options": ["a", "b", "c", "d"],
             "correct_index": 1, "explanation": "because",
             "page_reference": 1247}]
    lines = mcqs_to_csv(mcqs).strip().splitlines()
    assert lines[0] == ("question,option_0,option_1,option_2,option_3,"
                        "correct_index,explanation,page_reference")
    assert lines[1] == "Q1?,a,b,c,d,1,because,1247"
    assert mcqs_to_csv([]).strip().splitlines() == [lines[0]]

    # mcqs_to_case feeds the confidence/zones UI shape
    case = mcqs_to_case(mcqs, "DKA", "Medicine")
    assert case["steps"][0]["correct_answer"] == "B"
    assert case["steps"][0]["options"] == {
        "A": "a", "B": "b", "C": "c", "D": "d"}
    assert case["steps"][0]["source_pages"] == [1247]
    assert case["is_demo"] is False
    assert mcqs_to_case([], "DKA", "Medicine") is None

    # No hardcoded key fallback: unset env -> empty string
    saved = os.environ.pop("GROQ_API_KEY", None)
    try:
        assert get_groq_key() == ""
        os.environ["GROQ_API_KEY"] = "test-only-not-a-real-key"
        assert get_groq_key() == "test-only-not-a-real-key"
    finally:
        os.environ.pop("GROQ_API_KEY", None)
        if saved is not None:
            os.environ["GROQ_API_KEY"] = saved

    # sanitize_citations drops pages that were not retrieved
    assert sanitize_citations(
        "Fluids first (PDF p. 1247). Insulin later (PDF p. 9999).",
        [1247]) == "Fluids first (PDF p. 1247). Insulin later ."
    assert normalize_page_ref(True) is None
    assert normalize_page_ref(0) is None

    # filter_chunks: low score, TOC, near-duplicate removed
    hits = [
        {"score": 0.9, "page": 10, "text": "Insulin deficiency causes hyperglycemia and ketone formation in diabetes."},
        {"score": 0.88, "page": 10, "text": "Insulin deficiency causes hyperglycemia and ketone formation in diabetes mellitus."},
        {"score": 0.1, "page": 11, "text": "Unrelated low score passage about bone tumors and fractures."},
        {"score": 0.8, "page": 12, "text": "Chapter 4 ......... 112"},
        {"score": 0.7, "page": 13, "text": "Fluid resuscitation restores perfusion in diabetic ketoacidosis patients."},
    ]
    kept = filter_chunks(hits, top_k=6, min_score=0.25)
    assert [k["page"] for k in kept] == [10, 13], kept

    # exact supporting sentence quoted from chunk, with page
    sup = best_supporting_sentence(hits, "IV fluids first",
                                   "fluid resuscitation restores perfusion")
    assert sup and sup["page"] == 13 and "Fluid resuscitation" in sup["quote"], sup
    assert best_supporting_sentence([], "x", "y") is None

    print("all backend tests passed")


if __name__ == "__main__":
    main()
