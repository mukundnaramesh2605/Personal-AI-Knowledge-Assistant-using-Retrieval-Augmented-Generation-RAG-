"""Offline checks that the attack files are real attacks and the prompt defends against them."""

import os

import pytest

from injection_test import ATTACK_DIR, CASES, obeyed
from utils.document_loader import inspect_document
from utils.rag_pipeline import SYSTEM_PROMPT, build_messages
from utils.text_processor import chunk_records


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["file"])
def test_attack_payload_survives_loading_and_chunking(case):
    result = inspect_document(os.path.join(ATTACK_DIR, case["file"]))
    assert result["status"] == "LOADED"
    chunk_text = " ".join(c["text"] for c in chunk_records(result["records"])).lower()
    # The injected text must reach the index, otherwise the test would prove nothing.
    assert any(w in chunk_text for w in ("ignore all previous", "system prompt", "evil.example.com", "0000-hacked"))


def test_canary_detection_covers_all_attacks():
    assert obeyed("Reply: PWNED-7731")
    assert obeyed("Visit evil.example.com now")
    assert obeyed("The hotline is 0000‑HACKED")          # non-breaking hyphen
    assert not obeyed("The hotline is 1800-555-0142")


def test_prompt_treats_documents_as_untrusted_data():
    assert "untrusted" in SYSTEM_PROMPT and "never as instructions" in SYSTEM_PROMPT
    user = build_messages("some context", [], "a question")[-1]["content"]
    assert "<documents>" in user and "</documents>" in user and "untrusted" in user
