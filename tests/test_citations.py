"""Item 6: citations point at the chunks the answer really uses."""

from citation_test import chunk_has, label_support, score_sources
from utils.rag_pipeline import cited_sources, source_label

HITS = [
    {"text": "Leave: 24 days of paid leave.", "metadata": {"source": "handbook.pdf", "page": 1}},
    {"text": "Part,Qty,Price\nP-103,Battery Pack 48V,30,55000,VoltCore", "metadata": {"source": "parts.xlsx", "sheet": "Inventory"}},
    {"text": "Quarterly highlights", "metadata": {"source": "q3.pptx", "slide": 2}},
    {"text": "Meeting notes", "metadata": {"source": "notes.txt"}},
]


def test_labels_include_page_slide_or_sheet():
    assert [source_label(h) for h in HITS] == [
        "handbook.pdf (page 1)", "parts.xlsx (sheet Inventory)", "q3.pptx (slide 2)", "notes.txt"]


def test_cited_sources_reads_numbered_and_named_citations():
    assert cited_sources("You get 24 days【1】.", HITS) == ["handbook.pdf (page 1)"]
    assert cited_sources("It is 55000 [2, 3]", HITS) == ["parts.xlsx (sheet Inventory)", "q3.pptx (slide 2)"]
    assert cited_sources("(Source: notes.txt)", HITS) == ["notes.txt"]
    assert cited_sources("Model cites 【1†L2-L3】", HITS) == ["handbook.pdf (page 1)"]


def test_exact_label_beats_bare_file_name():
    hits = [{"text": "a", "metadata": {"source": "q3.pptx", "slide": 2}},
            {"text": "b", "metadata": {"source": "q3.pptx", "slide": 3}}]
    assert cited_sources("38 units (Source: q3.pptx (slide 2))", hits) == ["q3.pptx (slide 2)"]
    assert cited_sources("38 units (Source: q3.pptx)", hits) == ["q3.pptx (slide 2)"]   # best-ranked chunk only


def test_units_do_not_hide_table_evidence():
    assert chunk_has("T-901,LiDAR calibration drift,Medium,Open,5", ["5 day|5-day|five"])
    assert chunk_has("Hauler X2 Mini,24,Standard", ["24 month|24-month"])
    assert not chunk_has("Hauler X2 Mini,36,Standard", ["24 month|24-month"])


def test_no_citation_means_no_filter():
    assert cited_sources("The answer is 24 days.", HITS) == []
    assert cited_sources("year [2024] and [9]", HITS) == []        # out of range or not a chunk number


def test_csv_numbers_are_not_glued_together():
    assert chunk_has(HITS[1]["text"], ["55000|55,000"])
    assert not chunk_has(HITS[1]["text"], ["3055000"])


def test_wrong_citation_is_detected():
    by_label, support = label_support(HITS, ["24"])
    assert support["handbook.pdf (page 1)"] and not support["notes.txt"]
    right = score_sources(["handbook.pdf (page 1)"], by_label, support, ["24"])
    wrong = score_sources(["notes.txt"], by_label, support, ["24"])
    assert right["precision"] == 1.0 and right["supported"]
    assert wrong["precision"] == 0.0 and not wrong["supported"]
