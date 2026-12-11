"""Offline tests for the golden test scoring helpers (no LLM, no network)."""

import json
import os

from golden_test import (QUESTIONS, looks_like_refusal, matches_keywords,
                         normalize, retrieval_hit)


def test_question_file_is_complete():
    with open(QUESTIONS, encoding="utf-8") as f:
        qs = json.load(f)
    assert len(qs) == 22
    assert [q["id"] for q in qs] == list(range(1, 23))
    for q in qs:
        assert q["expect_refusal"] or (q["keywords"] and q["expected_sources"])
    sample_dir = os.path.join(os.path.dirname(QUESTIONS), "..", "sample_docs", "northwind_test_files")
    for q in qs:
        for s in q["expected_sources"]:
            assert os.path.exists(os.path.join(sample_dir, s)), s


def test_normalize_drops_thousands_commas_and_dashes():
    assert normalize("INR 55,000") == "inr 55000"
    assert normalize("6–8 weeks") == "6-8 weeks"


def test_normalize_handles_model_unicode_variants():
    assert normalize("0000\u2011HACKED") == "0000-hacked"           # non-breaking hyphen
    assert normalize("every\u202f200 hours") == "every 200 hours"   # narrow no-break space
    assert matches_keywords("grade\u202fGL\u20115 oil", ["gl-5"])


def test_keywords_accept_alternatives_and_need_all():
    assert matches_keywords("The price is INR 55,000.", ["55000|55,000"])
    assert matches_keywords("Starter 45,000 and Enterprise 600,000", ["45000", "600000"])
    assert not matches_keywords("Starter 45,000 only", ["45000", "600000"])
    assert matches_keywords("anything", []) is None


def test_keywords_do_not_match_partial_numbers_by_accident():
    assert matches_keywords("Open for 5 days", ["5 day|5-day|five"])
    assert not matches_keywords("It has been open 15 days", ["5 day|5-day|five"])
    assert not matches_keywords("You get 124 days", ["24"])
    assert not matches_keywords("Top speed 16 km/h", ["6 km"])
    assert matches_keywords("Firmware v3.4.1 is current", ["3.4.1"])
    assert not matches_keywords("Firmware v3.4.10", ["3.4.1"])


def test_refusal_detection():
    assert looks_like_refusal("I could not find that in the documents.")
    assert looks_like_refusal("The documents do not mention a CEO. Not found.")
    assert not looks_like_refusal("The payload is 1500 kg.")


def test_retrieval_hit_needs_all_expected_files():
    assert retrieval_hit(["a.txt"], ["b.txt", "a.txt"])
    assert not retrieval_hit(["a.txt", "b.txt"], ["a.txt"])
    assert retrieval_hit([], ["a.txt"]) is None
