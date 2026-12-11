"""Item 4: bad inputs. Wrong extension, binary junk, huge files, Tamil, emoji names."""

import os

import pytest

from utils import document_loader as dl
from utils.document_loader import inspect_document, load_documents_with_status
from utils.text_processor import chunk_records
from utils.uploads import store_uploads
from utils.vector_store import VectorStore

SAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "sample_docs", "northwind_test_files")
PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 2


def sample(name):
    with open(os.path.join(SAMPLES, name), "rb") as f:
        return f.read()


def check(tmp_path, name, data):
    paths, _ = store_uploads([(name, data)], str(tmp_path))
    return inspect_document(paths[0])


# ---------- Wrong extension ----------

@pytest.mark.parametrize("name, data_name, real", [
    ("handbook.txt", "company_handbook.pdf", "PDF"),
    ("spec.xlsx", "hauler_x2_spec.docx", "DOCX"),
    ("inventory.docx", "parts_inventory.xlsx", "XLSX"),
    ("deck.pdf", "q3_sales_review.pptx", "PPTX"),
])
def test_real_type_is_named_when_extension_is_wrong(tmp_path, name, data_name, real):
    r = check(tmp_path, name, sample(data_name))
    assert r["status"] == "FAILED" and not r["records"]
    assert f"really a {real} file" in r["reason"] and "Rename it" in r["reason"]


def test_image_renamed_to_text_is_failed_not_indexed(tmp_path):
    r = check(tmp_path, "photo.txt", PNG)
    assert r["status"] == "FAILED" and "PNG" in r["reason"]


def test_random_binary_without_a_known_signature_is_failed(tmp_path):
    r = check(tmp_path, "blob.txt", bytes((i * 37) % 256 for i in range(4000)))
    assert r["status"] == "FAILED" and "binary" in r["reason"].lower()


def test_text_named_pdf_is_failed(tmp_path):
    assert check(tmp_path, "notes.pdf", b"just plain text")["status"] == "FAILED"


def test_real_files_with_right_extension_still_load(tmp_path):
    for name in ("company_handbook.pdf", "hauler_x2_spec.docx", "parts_inventory.xlsx",
                 "q3_sales_review.pptx", "warranty_table.xls", "employees.csv"):
        assert check(tmp_path, name, sample(name))["status"] == "LOADED", name


# ---------- Very large file ----------

def test_huge_file_is_refused_with_a_clear_message(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "MAX_FILE_MB", 1)
    r = check(tmp_path, "huge.txt", b"hello world " * 200000)      # about 2.4 MB
    assert r["status"] == "FAILED" and "MB" in r["reason"] and "Split" in r["reason"]


def test_file_under_the_limit_loads(tmp_path):
    assert check(tmp_path, "ok.txt", b"hello world " * 1000)["status"] == "LOADED"


# ---------- Tamil ----------

TAMIL = "ஹாலர் X2 இயந்திரத்தின் அதிகபட்ச சுமை 1500 கிலோ ஆகும். ஊழியர்கள் ஆண்டுக்கு 24 நாட்கள் விடுப்பு பெறுகிறார்கள்."


def test_tamil_text_loads_intact_with_a_search_quality_warning(tmp_path):
    r = check(tmp_path, "tamil.txt", TAMIL.encode("utf-8"))
    assert r["status"] == "LOADED"
    assert "அதிகபட்ச சுமை" in r["records"][0]["text"]
    assert any("non-English" in w for w in r["warnings"]) and "non-English" in r["reason"]


def test_english_text_gets_no_language_warning(tmp_path):
    r = check(tmp_path, "en.txt", b"The Hauler X2 carries 1500 kg and runs for eight hours on a charge.")
    assert r["warnings"] == []


def test_mixed_text_with_mostly_english_is_not_flagged(tmp_path):
    r = check(tmp_path, "mix.txt", ("Hauler X2 spec sheet. Payload 1500 kg. " * 20 + "சுமை").encode("utf-8"))
    assert r["warnings"] == []


# ---------- Emoji and odd file names ----------

@pytest.mark.parametrize("name", ["📊 Q3 report 🚀.txt", "வருடாந்திர அறிக்கை.txt",
                                  "naïve café – résumé.txt", "name|with|pipes.txt", "a" * 180 + ".txt"])
def test_odd_file_names_work_end_to_end(tmp_path, name):
    paths, _ = store_uploads([(name, b"The support code for this file is 4711.")], str(tmp_path))
    records, statuses = load_documents_with_status(paths)
    assert statuses[0]["status"] == "LOADED" and statuses[0]["source"] == os.path.basename(paths[0])
    hit = VectorStore().build(chunk_records(records)).search("What is the support code?", k=1)[0]
    assert hit["metadata"]["source"] == os.path.basename(paths[0])
