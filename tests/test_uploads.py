"""Item 5: duplicate and updated files."""

import os

from utils.document_loader import inspect_document
from utils.text_processor import chunk_records, dedupe_chunks
from utils.uploads import safe_name, store_uploads
from utils.vector_store import VectorStore

SAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "sample_docs", "northwind_test_files")


def read(path):
    with open(path, "rb") as f:
        return f.read()


def test_identical_copy_with_another_name_is_skipped_and_reported(tmp_path):
    data = read(os.path.join(SAMPLES, "hauler_x2_spec.docx"))
    paths, notes = store_uploads([("spec.docx", data), ("spec_copy.docx", data)], str(tmp_path))
    assert [os.path.basename(p) for p in paths] == ["spec.docx"]
    assert notes == [{"source": "spec_copy.docx", "status": "DUPLICATE",
                      "reason": "Same content as spec.docx. Skipped."}]


def test_same_name_newer_upload_replaces_older_and_says_so(tmp_path):
    paths, notes = store_uploads([("policy.txt", b"Leave: 20 days"),
                                  ("other.txt", b"hello"),
                                  ("policy.txt", b"Leave: 24 days")], str(tmp_path))
    assert [os.path.basename(p) for p in paths] == ["other.txt", "policy.txt"]
    assert read(paths[1]) == b"Leave: 24 days"
    assert [n["status"] for n in notes] == ["REPLACED"] and notes[0]["source"] == "policy.txt"


def test_unique_files_pass_through_untouched(tmp_path):
    paths, notes = store_uploads([("a.txt", b"one"), ("b.txt", b"two")], str(tmp_path))
    assert len(paths) == 2 and notes == []


def test_names_cannot_escape_the_folder(tmp_path):
    folder = tmp_path / "up"
    folder.mkdir()
    paths, _ = store_uploads([("../../evil.txt", b"x"), ("..\\..\\evil2.txt", b"y")], str(folder))
    assert all(os.path.dirname(p) == str(folder) for p in paths)
    assert sorted(os.listdir(tmp_path)) == ["up"]
    assert safe_name("") == "file" and safe_name("...") == "file"


def test_identical_chunks_are_removed():
    chunks = [{"text": "Same  text", "metadata": {"source": "a"}},
              {"text": "same text", "metadata": {"source": "b"}},
              {"text": "different", "metadata": {"source": "b"}}]
    assert [c["metadata"]["source"] for c in dedupe_chunks(chunks)] == ["a", "b"]


def test_a_copy_no_longer_fills_the_top_results(tmp_path):
    data = read(os.path.join(SAMPLES, "hauler_x2_spec.docx"))
    paths, _ = store_uploads([("spec.docx", data), ("spec_copy.docx", data)], str(tmp_path))
    records = [r for p in paths for r in inspect_document(p)["records"]]
    store = VectorStore().build(chunk_records(records))
    texts = [h["text"] for h in store.search("What is the maximum payload?", k=4)]
    assert len(texts) == len(set(texts))
