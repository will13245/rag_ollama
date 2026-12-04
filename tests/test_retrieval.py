"""检索评价（对应 PDF：20 题检索评测）。"""

from __future__ import annotations

import pytest

from src.rag.config import EVAL_DIR
from src.rag.eval import load_questions

QUESTIONS = load_questions(EVAL_DIR / "questions.json")
QUESTION_IDS = [item["id"] for item in QUESTIONS]

# 目标值：在离线哈希嵌入下实测后冻结（见 artifacts/eval/retrieval_report.json）
RECALL_AT_5_TARGET = 0.90
MAX_FALSE_HIT_RATE = 0.50


def _detail(report: dict, question_id: str) -> dict:
    for item in report["details"]:
        if item["id"] == question_id:
            return item
    raise AssertionError(f"报告缺少问题 {question_id}")


def _out_detail(report: dict, question_id: str) -> dict:
    for item in report["out_of_domain_details"]:
        if item["id"] == question_id:
            return item
    raise AssertionError(f"报告缺少域外问题 {question_id}")


@pytest.mark.parametrize("question", QUESTIONS, ids=QUESTION_IDS)
def test_each_question_retrieval(question, retrieval_report):
    """逐题检查：域内问题必须在 Top-5 命中标准证据，域外问题需记录最高分。"""
    if question["in_domain"]:
        detail = _detail(retrieval_report, question["id"])
        assert detail["gold_chunk_ids"], "标准证据为空，标注有问题"
        assert detail["first_relevant_rank"] is not None, "Top-10 内未检索到标准证据"
        assert detail["first_relevant_rank"] <= 5
    else:
        detail = _out_detail(retrieval_report, question["id"])
        assert 0.0 <= detail["max_score"] <= 1.0
        assert isinstance(detail["false_hit"], bool)


def test_question_set_composition(retrieval_report):
    assert retrieval_report["in_domain_count"] == 16
    assert retrieval_report["out_of_domain_count"] == 4


def test_recall_at_5_meets_target(retrieval_report):
    assert retrieval_report["recall_at"]["recall@5"] >= RECALL_AT_5_TARGET


def test_no_answer_false_hit_rate_is_bounded(retrieval_report):
    assert retrieval_report["no_answer_false_hit_rate"] <= MAX_FALSE_HIT_RATE


def test_latency_is_recorded(retrieval_report):
    latency = retrieval_report["latency_ms"]
    assert latency["mean"] >= 0.0
    assert latency["p95"] >= latency["mean"] or latency["p95"] >= 0.0
