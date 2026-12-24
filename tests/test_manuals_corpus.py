"""The gold answers for the real manuals must be on the pages they name."""

from __future__ import annotations

import json
from pathlib import Path

from localrag.chunking import build_chunks
from localrag.evaluate import _normalize, eval_retrieval

ROOT = Path(__file__).resolve().parent.parent


def _gold() -> list[dict]:
    lines = (ROOT / "data/gold/questions_manuals.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_expected_answers_are_on_the_named_page():
    pages: dict[tuple[str, str], str] = {}
    for c in build_chunks(ROOT / "data" / "corpus_manuals"):
        pages[c.doc_id, c.section] = pages.get((c.doc_id, c.section), "") + " " + c.text
    missing = []
    for q in _gold():
        for doc in q["expected_doc_ids"]:
            for section in q["expected_sections"]:
                text = _normalize(pages.get((doc, section), ""))
                missing += [(q["id"], s) for s in q["expected_answer_substrings"]
                            if _normalize(s) not in text]
    assert missing == []


def test_right_document_on_the_wrong_page_is_a_miss(retriever, settings):
    q = {"id": "Q", "question": "CNC-07 fault codes", "expected_doc_ids": ["MANUAL-CNC-07"]}
    anywhere = eval_retrieval(retriever, [q], configs=("bm25_only",), settings=settings)
    q = {**q, "expected_sections": ["§99"]}
    wrong_page = eval_retrieval(retriever, [q], configs=("bm25_only",), settings=settings)
    assert anywhere["configs"]["bm25_only"]["recall@5"] == 1.0
    assert wrong_page["configs"]["bm25_only"]["recall@5"] == 0.0
