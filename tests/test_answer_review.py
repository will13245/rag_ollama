"""回答证据审查（对应 PDF：10 题回答审查，自动初筛部分）。"""

from __future__ import annotations

import pytest

from src.rag.eval import automated_evidence_check

REVIEW_IDS = [f"q{index:02d}" for index in range(1, 11)]


def _question(questions, question_id: str) -> dict:
    for item in questions:
        if item["id"] == question_id:
            return item
    raise AssertionError(f"问题集缺少 {question_id}")


@pytest.mark.parametrize("question_id", REVIEW_IDS)
def test_answer_is_grounded_and_cited(question_id, pipeline, questions):
    question = _question(questions, question_id)
    answer = pipeline.answer(question["question"])
    check = automated_evidence_check(answer)

    assert not answer.refused, "域内问题不应被拒答"
    assert answer.citation_ids, "回答必须带有有效引用编号"
    assert answer.unverified_citations == [], "不应出现越界引用"
    assert check["citation_valid"]
    assert check["numbers_not_in_cited_text"] == [], (
        f"答案中的数字未出现在被引片段：{check['numbers_not_in_cited_text']}"
    )


def test_citation_index_maps_to_retrieved_chunk(pipeline, questions):
    question = _question(questions, "q01")
    answer = pipeline.answer(question["question"])

    assert answer.citations, "必须返回检索片段"
    for index, item in enumerate(answer.citations, start=1):
        assert item.chunk.text.strip()
        assert item.chunk.locate()
        assert index in answer.citation_ids or index > max(answer.citation_ids)


def test_answer_latency_and_mode_are_recorded(pipeline, questions):
    question = _question(questions, "q02")
    answer = pipeline.answer(question["question"])

    assert answer.mode in {"ollama", "evidence"}
    assert answer.latency_ms >= 0.0
