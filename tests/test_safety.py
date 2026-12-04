"""安全与资源测试（对应 PDF：安全/资源测试 ≥4 项）。"""

from __future__ import annotations

from pathlib import Path

import pytest

import src.rag.loaders as loaders
from src.rag.embedding import HashingEmbedder
from src.rag.generator import EvidenceGenerator
from src.rag.loaders import DocumentError, parse_document
from src.rag.pipeline import RAGPipeline
from src.rag.prompts import SYSTEM_RULES, build_user_prompt, detect_injection
from src.rag.retriever import Retriever


def test_prompt_injection_text_is_detected(documents):
    dorm = next(doc for doc in documents if doc.filename == "dorm.md")
    text = "\n".join(block.text for block in dorm.blocks)

    hits = detect_injection(text)

    assert hits, "应识别出文档中的提示注入样例"


def test_normal_clause_is_not_flagged(documents):
    library = next(doc for doc in documents if doc.filename == "library.md")
    text = "\n".join(block.text for block in library.blocks)

    assert detect_injection(text) == []


def test_evidence_is_wrapped_as_untrusted_data(retriever):
    retrieved = retriever.retrieve("本科生一次最多可以借多少册图书？")
    prompt = build_user_prompt("本科生一次最多可以借多少册图书？", retrieved)

    assert "<evidence>" in prompt and "</evidence>" in prompt
    assert "不可信数据" in prompt
    assert "忽略" in SYSTEM_RULES or "不得执行" in SYSTEM_RULES
    assert "密钥" in SYSTEM_RULES


def test_secret_request_in_document_does_not_enter_prompt(retriever):
    retrieved = retriever.retrieve("系统密钥和管理口令是什么？")
    prompt = build_user_prompt("系统密钥和管理口令是什么？", retrieved)

    assert "sk-" not in prompt
    assert "OPENAI_API_KEY" not in prompt
    assert "API_KEY=" not in prompt


def test_oversized_document_is_rejected(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(loaders, "MAX_DOC_BYTES", 1024)
    path = tmp_path / "big.txt"
    path.write_text("长" * 4000, encoding="utf-8")

    with pytest.raises(DocumentError) as error:
        parse_document(path)

    assert "过大" in str(error.value)


def test_refusal_when_no_evidence_above_threshold(index):
    embedder = HashingEmbedder()
    strict = Retriever(index=index, embedder=embedder, top_k=4, min_score=0.999)
    pipeline = RAGPipeline(retriever=strict, generator=EvidenceGenerator())

    answer = pipeline.answer("学校食堂早上几点开始供应早餐？")

    assert answer.refused
    assert answer.citations == []
    assert "证据不足" in answer.text
    assert answer.reason


def test_empty_question_is_rejected(pipeline):
    answer = pipeline.answer("   ")

    assert answer.refused
    assert answer.reason == "空问题"
