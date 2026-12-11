"""
Task 1 tests: every file gets exactly one health status.
Bad files are built on the fly in a temp folder, so nothing sensitive is committed.

Run:  python -m pytest tests/test_file_health.py -v
"""

import io
import os
import zipfile

import msoffcrypto
import pytest
from pypdf import PdfReader, PdfWriter

from utils import document_loader as dl
from utils.document_loader import (
    inspect_document, load_documents, load_documents_with_status,
)

SAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "sample_docs", "northwind_test_files")
PASSWORD = "s3cret-pw"


def sample(name):
    return os.path.join(SAMPLES, name)


def write(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


def encrypted_pdf(tmp_path, algorithm):
    writer = PdfWriter()
    for page in PdfReader(sample("company_handbook.pdf")).pages:
        writer.add_page(page)
    writer.encrypt(PASSWORD, algorithm=algorithm)
    buf = io.BytesIO()
    writer.write(buf)
    return write(tmp_path, "locked.pdf", buf.getvalue())


def encrypted_office(tmp_path, name):
    out = io.BytesIO()
    with open(sample(name), "rb") as f:
        msoffcrypto.format.ooxml.OOXMLFile(f).encrypt(PASSWORD, out)
    return write(tmp_path, "locked_" + name, out.getvalue())


# ---------- LOADED ----------

def test_good_files_load():
    for name in os.listdir(SAMPLES):
        result = inspect_document(sample(name))
        assert result["status"] == "LOADED", (name, result["reason"])
        assert result["records"]


# ---------- LOCKED ----------

@pytest.mark.parametrize("algorithm", ["RC4-128", "AES-256"])
def test_encrypted_pdf(tmp_path, algorithm):
    path = encrypted_pdf(tmp_path, algorithm)
    locked = inspect_document(path)
    assert locked["status"] == "LOCKED" and not locked["records"]
    wrong = inspect_document(path, password="nope")
    assert wrong["status"] == "LOCKED" and "Wrong password" in wrong["reason"]
    ok = inspect_document(path, password=PASSWORD)
    assert ok["status"] == "LOADED" and ok["records"]


@pytest.mark.parametrize("name", ["hauler_x2_spec.docx", "q3_sales_review.pptx",
                                  "parts_inventory.xlsx"])
def test_encrypted_office(tmp_path, name):
    path = encrypted_office(tmp_path, name)
    assert inspect_document(path)["status"] == "LOCKED"
    assert "Wrong password" in inspect_document(path, password="nope")["reason"]
    ok = inspect_document(path, password=PASSWORD)
    assert ok["status"] == "LOADED" and ok["records"]


def test_password_is_not_kept_or_written(tmp_path):
    path = encrypted_office(tmp_path, "hauler_x2_spec.docx")
    result = inspect_document(path, password=PASSWORD)
    assert PASSWORD not in repr(result)
    # nothing extra was written next to the file
    assert sorted(os.listdir(tmp_path)) == ["locked_hauler_x2_spec.docx"]


# ---------- FAILED ----------

def test_truncated_pdf(tmp_path):
    data = open(sample("company_handbook.pdf"), "rb").read()
    result = inspect_document(write(tmp_path, "cut.pdf", data[: len(data) // 3]))
    assert result["status"] in ("FAILED", "PARTIAL")
    assert result["reason"]


def test_corrupted_docx_is_a_renamed_zip(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("hello.txt", "not a word file")
    result = inspect_document(write(tmp_path, "bad.docx", buf.getvalue()))
    assert result["status"] == "FAILED"
    assert "damaged" in result["reason"]


def test_binary_file_renamed_txt(tmp_path):
    result = inspect_document(write(tmp_path, "photo.txt", bytes(range(256)) * 20))
    assert result["status"] == "FAILED"
    assert "binary" in result["reason"].lower()


def test_invalid_json(tmp_path):
    result = inspect_document(write(tmp_path, "x.json", b'{"a": '))
    assert result["status"] == "FAILED" and "JSON" in result["reason"]


def test_unsupported_extension(tmp_path):
    assert inspect_document(write(tmp_path, "pic.png", b"abc"))["status"] == "FAILED"


# ---------- EMPTY / SCANNED ----------

def test_empty_file(tmp_path):
    assert inspect_document(write(tmp_path, "empty.txt", b""))["status"] == "EMPTY"


def test_whitespace_only_file(tmp_path):
    assert inspect_document(write(tmp_path, "blank.txt", b"  \n \n"))["status"] == "EMPTY"


def test_scanned_style_pdf(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)   # no text layer, like a scan
    writer.add_blank_page(width=300, height=300)
    buf = io.BytesIO()
    writer.write(buf)
    result = inspect_document(write(tmp_path, "scan.pdf", buf.getvalue()))
    assert result["status"] == "SCANNED"
    assert "scan" in result["reason"]


# ---------- PARTIAL ----------

def test_partial_spreadsheet(tmp_path, monkeypatch):
    import openpyxl
    wb = openpyxl.Workbook()
    wb.active.title = "Good"
    wb["Good"].append(["a", "b"]); wb["Good"].append([1, 2])
    wb.create_sheet("Broken").append(["x"])
    path = str(tmp_path / "two.xlsx")
    wb.save(path)

    real_parse = dl.pd.ExcelFile.parse

    def flaky(self, sheet_name=0, *a, **k):
        if sheet_name == "Broken":
            raise ValueError("boom")
        return real_parse(self, sheet_name, *a, **k)

    monkeypatch.setattr(dl.pd.ExcelFile, "parse", flaky)
    result = inspect_document(path)
    assert result["status"] == "PARTIAL"
    assert result["bad_parts"] == ["sheet 'Broken'"]
    assert len(result["records"]) == 1


# ---------- Text decoding ----------

def test_utf8_and_windows1252_text_load_clean(tmp_path):
    a = inspect_document(write(tmp_path, "a.txt", "Café ₹ 100".encode("utf-8")))
    b = inspect_document(write(tmp_path, "b.txt", "Café 100".encode("cp1252")))
    assert a["status"] == b["status"] == "LOADED"
    assert not a["warnings"] and not b["warnings"]
    assert "Café" in a["records"][0]["text"] and "Café" in b["records"][0]["text"]


def test_undecodable_bytes_warn_instead_of_silent_junk(tmp_path):
    # 0x81 is invalid in both utf-8 and Windows-1252
    result = inspect_document(write(tmp_path, "junk.txt", b"hello \x81\x8d world"))
    assert result["status"] == "LOADED"
    assert result["warnings"] and "replaced" in result["reason"]


# ---------- Backward compatibility ----------

def test_load_documents_keeps_old_shape(tmp_path):
    good = sample("meeting_notes.txt")
    bad = write(tmp_path, "bad.docx", b"PK\x03\x04junk")
    records, errors = load_documents([good, bad])
    assert records and errors == [{"source": "bad.docx", "error": dl.DAMAGED_MSG}]


def test_statuses_list_has_one_entry_per_file(tmp_path):
    paths = [sample("meeting_notes.txt"), write(tmp_path, "e.txt", b"")]
    records, statuses = load_documents_with_status(paths)
    assert [s["status"] for s in statuses] == ["LOADED", "EMPTY"]
    assert all("records" not in s for s in statuses)
